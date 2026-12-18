// Sampled, bucketed flop CFR with bilateral hidden continuation choices.
// A minibatch is evaluated against ONE frozen strategy. Both seat traversals,
// all rollout values and all finite checks finish before any table is published.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <vector>

namespace flop {
struct Expired {};
struct Invalid {};
struct Capacity {};
using Vec = std::vector<double>;
using Clock = std::chrono::steady_clock;

// A persistent team including the calling thread. Each task is an independent
// sampled private deal, not a competing update to a shared regret table.
class Pool {
  std::vector<std::thread> workers;
  std::mutex mutex;
  std::condition_variable ready, done;
  bool stopping = false;
  uint64_t generation = 0;
  int remaining = 0, count = 0;
  std::atomic<int> next{0};
  std::function<void(int)> work;
  std::exception_ptr error;
  void execute() {
    try {
      for (int i = next.fetch_add(1); i < count; i = next.fetch_add(1)) {
        auto now = active.fetch_add(1) + 1, high = peak.load();
        while (high < now && !peak.compare_exchange_weak(high, now)) {}
        try { work(i); } catch (...) { active.fetch_sub(1); throw; }
        active.fetch_sub(1); jobs.fetch_add(1);
      }
    } catch (...) {
      next.store(count);
      std::lock_guard<std::mutex> lock(mutex);
      if (!error) error = std::current_exception();
    }
  }
public:
  std::atomic<uint64_t> active{0}, peak{0}, jobs{0};
  int size;
  explicit Pool(int n): size(n) {
    if (n < 1 || n > 256) throw Invalid();
    try {
      for (int i = 1; i < n; ++i) workers.emplace_back([this] {
        uint64_t seen = 0;
        for (;;) {
          { std::unique_lock<std::mutex> lock(mutex);
            ready.wait(lock, [&] { return stopping || generation != seen; });
            if (stopping) return;
            seen = generation; }
          execute();
          { std::lock_guard<std::mutex> lock(mutex); --remaining; }
          done.notify_one();
        }
      });
    } catch (...) {
      { std::lock_guard<std::mutex> lock(mutex); stopping = true; }
      ready.notify_all();
      for (auto &worker: workers) worker.join();
      throw;
    }
  }
  ~Pool() {
    { std::lock_guard<std::mutex> lock(mutex); stopping = true; }
    ready.notify_all();
    for (auto &worker: workers) worker.join();
  }
  template<class F> void each(int n, F function) {
    if (n <= 0) return;
    if (size == 1 || n == 1) {
      peak.store(std::max<uint64_t>(1, peak.load()));
      for (int i = 0; i < n; ++i) { function(i); jobs.fetch_add(1); }
      return;
    }
    { std::lock_guard<std::mutex> lock(mutex);
      count = n; next.store(0); error = nullptr; work = function;
      remaining = size - 1; ++generation; }
    ready.notify_all(); execute();
    std::unique_lock<std::mutex> lock(mutex);
    done.wait(lock, [&] { return remaining == 0; });
    work = nullptr;
    if (error) std::rethrow_exception(error);
  }
};

struct Table { int actions; int64_t offset; };
struct Request { int32_t sample, boundary, first, second; };
struct Entry {
  int table = -1, bucket = -1, actor = -1, request = -1;
  int selected = -1;
  double constant = 0.;
  double incoming_ratio = 1., selected_ratio = 1.;
  std::vector<int> children;
};
struct Delta {
  Vec regret, average;
  double regret_weight = 0., average_weight = 0.;
  uint64_t regret_visits = 0, average_visits = 0;
  explicit Delta(int actions): regret(actions, 0.), average(actions, 0.) {}
};
struct Job {
  int sample, bucket[2], roots[2];
  double importance;
  size_t request_base = 0;
  std::vector<Entry> entries;
  std::vector<Request> requests;
  std::unordered_map<int64_t, Delta> updates;
  std::mt19937_64 rng;
  Job(int index, int first, int second, double weight, uint64_t seed):
    sample(index), bucket{first, second}, importance(weight), rng(seed) {}
};

struct Solver {
  int N, B;
  double exploration;
  Pool pool;
  std::vector<int32_t> nodes, children;
  Vec constants, prior, sampling_prior, regret, average, sigma, variable_sigma, table_floor;
  Vec regret_weight, regret_weight2, average_weight, average_weight2;
  std::vector<Table> tables;
  std::vector<uint64_t> regret_visits, average_visits;
  std::vector<std::unique_ptr<Job>> pending;
  std::vector<Request> requests;
  uint64_t memory_limit, base_bytes;
  std::atomic<uint64_t> pending_bytes{0};
  uint64_t peak_bytes = 0, rounds = 0, samples = 0, leaf_requests = 0;
  uint64_t aborts = 0, prepared_nodes = 0;
  bool staged = false;
  Clock::time_point end;

  Solver(int n, int buckets, int threads, double action_exploration, double blueprint_floor, const int32_t *packed,
         const int32_t *edges, int edge_count, const double *values,
         int table_count, const int32_t *action_counts, const double *priors,
         const double *sampling_priors,
         uint64_t memory_bytes): N(n), B(buckets), exploration(action_exploration), pool(threads),
         nodes(packed, packed + 8 * n), children(edges, edges + edge_count),
         constants(values, values + n), memory_limit(memory_bytes) {
    if (!std::isfinite(exploration) || exploration < 0. || exploration > 1.) throw Invalid();
    if (!std::isfinite(blueprint_floor) || blueprint_floor < 0. || blueprint_floor >= 1.) throw Invalid();
    int64_t offset = 0;
    for (int i = 0; i < table_count; ++i) {
      int count = action_counts[i];
      if (count < 1 || count > 64) throw Invalid();
      tables.push_back(Table{count, offset}); offset += int64_t(B) * count;
    }
    base_bytes = uint64_t(offset) * sizeof(double) * 10 +
      uint64_t(table_count) * B * sizeof(uint64_t) * 14 +
      uint64_t(n) * 128 + uint64_t(threads) * 1024 * 1024;
    if (base_bytes > memory_limit) throw Capacity();
    prior.assign(priors, priors + offset);
    sampling_prior.assign(sampling_priors, sampling_priors + offset);
    regret.assign(offset, 0.); average.assign(offset, 0.); sigma = variable_sigma = prior;
    table_floor.assign(table_count, 0.);
    // Only public betting strategies are constrained. Hidden continuation
    // choices retain their unrestricted original game.
    for (int node = 0; node < N; ++node)
      if (nodes[8 * node] == 0) table_floor[nodes[8 * node + 4]] = blueprint_floor;
    regret_visits.assign(int64_t(table_count) * B, 0);
    average_visits.assign(int64_t(table_count) * B, 0);
    regret_weight.assign(int64_t(table_count) * B, 0.);
    regret_weight2 = average_weight = average_weight2 = regret_weight;
    peak_bytes = base_bytes;
  }
  void deadline(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0) throw Invalid();
    end = Clock::now() + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));
  }
  void check() const { if (Clock::now() >= end) throw Expired(); }
  void admit(uint64_t bytes) {
    uint64_t used = pending_bytes.fetch_add(bytes) + bytes;
    if (used > memory_limit - base_bytes) throw Capacity();
  }
  int entry(Job &job, Entry item) {
    // Conservative bound covers vector capacity, request copies and row deltas.
    admit(512 + item.children.size() * 16);
    int id = int(job.entries.size()); job.entries.push_back(std::move(item)); return id;
  }
  int leaf(Job &job, int boundary, int first, int second) {
    check(); admit(64);
    Entry result; result.request = int(job.requests.size());
    job.requests.push_back(Request{job.sample, boundary, first, second});
    return entry(job, std::move(result));
  }
  int choose(Job &job, const double *probabilities, int count) {
    // Exact reproducibility across native thread counts: RNG belongs to deal.
    double target = double(job.rng() >> 11) * (1. / 9007199254740992.);
    double mass = 0.; int last = 0;
    for (int i = 0; i < count; ++i) {
      if (probabilities[i] > 0) last = i;
      mass += probabilities[i]; if (target < mass) return i;
    }
    return last;
  }
  template<class Next> int decision(Job &job, int table, int actor,
                                   int traverser, double incoming_ratio, Next child) {
    check(); auto descriptor = tables.at(table);
    int bucket = job.bucket[actor];
    const double *policy = sigma.data() + descriptor.offset + int64_t(bucket) * descriptor.actions;
    Entry result; result.table = table; result.actor = actor; result.bucket = bucket;
    result.incoming_ratio = incoming_ratio;
    if (actor == traverser) {
      result.children.reserve(descriptor.actions);
      for (int action = 0; action < descriptor.actions; ++action)
        result.children.push_back(child(action, incoming_ratio));
    } else {
      Vec proposal(descriptor.actions);
      for (int a = 0; a < descriptor.actions; ++a)
        proposal[a] = (1. - exploration) * policy[a] + exploration *
          sampling_prior[descriptor.offset + int64_t(bucket) * descriptor.actions + a];
      result.selected = choose(job, proposal.data(), descriptor.actions);
      result.selected_ratio = policy[result.selected] / proposal[result.selected];
      double child_ratio = incoming_ratio * result.selected_ratio;
      if (!std::isfinite(child_ratio)) throw Invalid();
      // A proposal may sample a zero-target action. It has zero descendant
      // contribution, while this information set still contributes its average.
      if (result.selected_ratio > 0.)
        result.children.push_back(child(result.selected, child_ratio));
    }
    return entry(job, std::move(result));
  }
  int boundary(Job &job, int node, int traverser, int stage,
               double incoming_ratio, int first = -1) {
    auto meta = nodes.data() + 8 * node;
    // Stage 1 table does NOT depend on stage 0's hidden choice.
    return decision(job, meta[4 + stage], stage, traverser, incoming_ratio,
      [&](int action, double child_ratio) {
      return stage == 0 ? boundary(job, node, traverser, 1, child_ratio, action) :
        leaf(job, meta[6], first, action);
    });
  }
  int walk(Job &job, int node, int traverser, double incoming_ratio = 1.) {
    check(); auto meta = nodes.data() + 8 * node;
    if (meta[0] == 0) {
      return decision(job, meta[4], meta[1], traverser, incoming_ratio,
        [&](int action, double child_ratio) {
        return walk(job, children.at(meta[2] + action), traverser, child_ratio);
      });
    }
    if (meta[0] == 1) return boundary(job, node, traverser, 0, incoming_ratio);
    if (meta[0] == 2) { Entry result; result.constant = constants[node]; return entry(job, std::move(result)); }
    if (meta[0] == 3) return leaf(job, meta[6], 0, 0);
    throw Invalid();
  }
  void discard(bool aborted = true) {
    if (aborted && (!pending.empty() || staged)) ++aborts;
    pending.clear(); requests.clear(); pending_bytes.store(0); staged = false;
  }
  void prepare(int count, const int32_t *buckets, const double *weights,
               const uint64_t *seeds, double seconds) {
    if (staged) throw Invalid();
    discard(false); deadline(seconds); check();
    // Frozen profile shared by both players and every sample in this round.
    pool.each(int(tables.size()) * B, [&](int row) {
      check(); auto table = tables[row / B]; int bucket = row % B;
      int64_t offset = table.offset + int64_t(bucket) * table.actions;
      double total = 0.;
      for (int a = 0; a < table.actions; ++a) total += std::max(0., regret[offset + a]);
      double floor = table_floor[row / B];
      for (int a = 0; a < table.actions; ++a) {
        variable_sigma[offset + a] = total > 0 ? std::max(0., regret[offset + a]) / total : prior[offset + a];
        sigma[offset + a] = floor * prior[offset + a] + (1. - floor) * variable_sigma[offset + a];
      }
    });
    pending.reserve(count);
    for (int i = 0; i < count; ++i)
      pending.emplace_back(new Job(i, buckets[2 * i], buckets[2 * i + 1], weights[i], seeds[i]));
    pool.each(count, [&](int i) {
      auto &job = *pending[i];
      for (int player = 0; player < 2; ++player) job.roots[player] = walk(job, 0, player);
    });
    check();
    for (auto &job: pending) {
      check(); job->request_base = requests.size();
      requests.insert(requests.end(), job->requests.begin(), job->requests.end());
      prepared_nodes += job->entries.size();
    }
    peak_bytes = std::max(peak_bytes, base_bytes + pending_bytes.load()); staged = true;
  }
  double evaluate(Job &job, int id, int traverser, const double *values) {
    check(); const auto &item = job.entries.at(id);
    if (item.table < 0) {
      double result = item.request < 0 ? item.constant : values[job.request_base + item.request];
      return traverser == 0 ? result : -result;
    }
    auto table = tables[item.table];
    double update_weight = job.importance * item.incoming_ratio;
    if (!std::isfinite(update_weight)) throw Invalid();
    if (update_weight > 0.)
      job.updates.try_emplace(int64_t(item.table) * B + item.bucket, table.actions);
    // unordered_map rehash may occur recursively, so don't retain a reference
    // into the map across recursive evaluate() calls.
    const double *policy = sigma.data() + table.offset + int64_t(item.bucket) * table.actions;
    if (item.actor != traverser) {
      double result = item.children.empty() ? 0. : item.selected_ratio *
        evaluate(job, item.children[0], traverser, values);
      if (update_weight > 0.) {
        auto &update = job.updates.at(int64_t(item.table) * B + item.bucket);
        for (int a = 0; a < table.actions; ++a)
          update.average[a] += update_weight * policy[a];
        ++update.average_visits;
        update.average_weight += update_weight;
      }
      return result;
    }
    Vec outcomes(table.actions); double result = 0.;
    for (int a = 0; a < table.actions; ++a) {
      outcomes[a] = evaluate(job, item.children[a], traverser, values);
      result += policy[a] * outcomes[a];
    }
    if (update_weight > 0.) {
      auto &update = job.updates.at(int64_t(item.table) * B + item.bucket);
      // Virtual action a plays floor*blueprint + (1-floor)*e_a. Regrets
      // compare these virtual actions, while traversal, p/q and averages use
      // the actual mixed behavior sigma. At floor=0 this is ordinary CFR.
      double floor = table_floor[item.table], variable_value = 0.;
      const double *variable = variable_sigma.data() + table.offset + int64_t(item.bucket) * table.actions;
      for (int a = 0; a < table.actions; ++a) variable_value += variable[a] * outcomes[a];
      for (int a = 0; a < table.actions; ++a)
        update.regret[a] += update_weight * (1. - floor) * (outcomes[a] - variable_value);
      ++update.regret_visits;
      update.regret_weight += update_weight;
    }
    return result;
  }
  void commit(const double *values, int value_count, double seconds) {
    if (!staged || value_count != int(requests.size())) throw Invalid();
    deadline(seconds); check();
    for (int i = 0; i < value_count; ++i) if (!std::isfinite(values[i])) throw Invalid();
    pool.each(int(pending.size()), [&](int index) {
      auto &job = *pending[index];
      for (int player = 0; player < 2; ++player) evaluate(job, job.roots[player], player, values);
    });
    check();
    Vec next_regret = regret, next_average = average;
    auto next_regret_visits = regret_visits, next_average_visits = average_visits;
    auto rw = regret_weight, rw2 = regret_weight2, aw = average_weight, aw2 = average_weight2;
    double scale = 1. / double(pending.size()), average_weight = double(rounds + 1);
    // Stable deal order makes the result independent of work scheduling.
    for (const auto &job: pending) {
      check();
      for (const auto &pair: job->updates) {
        auto row = pair.first; const auto &delta = pair.second;
        auto table = tables[row / B]; int bucket = int(row % B);
        auto offset = table.offset + int64_t(bucket) * table.actions;
        for (int a = 0; a < table.actions; ++a) {
          next_regret[offset + a] += scale * delta.regret[a];
          next_average[offset + a] += scale * average_weight * delta.average[a];
        }
        next_regret_visits[row] += delta.regret_visits;
        next_average_visits[row] += delta.average_visits;
        // Cluster repeated hidden-choice visits by private-deal job: they are
        // correlated and must not count as independent support. Exclude the
        // deterministic linear averaging weight from this sampling ESS.
        rw[row] += delta.regret_weight;
        rw2[row] += delta.regret_weight * delta.regret_weight;
        aw[row] += delta.average_weight;
        aw2[row] += delta.average_weight * delta.average_weight;
      }
    }
    for (size_t i = 0; i < next_regret.size(); ++i) {
      if ((i & 4095) == 0) check();
      if (!std::isfinite(next_regret[i]) || !std::isfinite(next_average[i])) throw Invalid();
    }
    check();
    for (size_t i = 0; i < rw.size(); ++i) {
      if ((i & 4095) == 0) check();
      if (!std::isfinite(rw[i]) || !std::isfinite(rw2[i]) ||
          !std::isfinite(aw[i]) || !std::isfinite(aw2[i])) throw Invalid();
    }
    check();
    // All fallible and interruptible work precedes the constant-time swaps.
    regret.swap(next_regret); average.swap(next_average);
    regret_visits.swap(next_regret_visits); average_visits.swap(next_average_visits);
    regret_weight.swap(rw); regret_weight2.swap(rw2);
    this->average_weight.swap(aw); average_weight2.swap(aw2);
    ++rounds; samples += pending.size(); leaf_requests += requests.size();
    discard(false);
  }
};
}

extern "C" void *hunl_flop_create(int n, int buckets, int threads, double exploration, double blueprint_floor,
    const int32_t *nodes, const int32_t *children, int edges, const double *values,
    int tables, const int32_t *counts, const double *priors,
    const double *sampling_priors, uint64_t memory_limit) {
  try { return new flop::Solver(n, buckets, threads, exploration, blueprint_floor, nodes, children, edges, values,
                               tables, counts, priors, sampling_priors, memory_limit); }
  catch (...) { return nullptr; }
}
extern "C" void hunl_flop_destroy(void *handle) { delete static_cast<flop::Solver *>(handle); }
extern "C" void hunl_flop_discard(void *handle) { static_cast<flop::Solver *>(handle)->discard(); }
extern "C" int hunl_flop_prepare(void *handle, int count, const int32_t *buckets,
    const double *weights, const uint64_t *seeds, double seconds) {
  auto solver = static_cast<flop::Solver *>(handle);
  try { solver->prepare(count, buckets, weights, seeds, seconds); return int(solver->requests.size()); }
  catch (flop::Expired &) { solver->discard(); return -1; }
  catch (flop::Capacity &) { solver->discard(); return -3; }
  catch (...) { solver->discard(); return -2; }
}
extern "C" void hunl_flop_requests(void *handle, int32_t *output) {
  auto solver = static_cast<flop::Solver *>(handle);
  for (size_t i = 0; i < solver->requests.size(); ++i) {
    auto &request = solver->requests[i];
    output[4*i] = request.sample; output[4*i+1] = request.boundary;
    output[4*i+2] = request.first; output[4*i+3] = request.second;
  }
}
extern "C" int hunl_flop_commit(void *handle, const double *values, int count, double seconds) {
  auto solver = static_cast<flop::Solver *>(handle);
  try { solver->commit(values, count, seconds); return 1; }
  catch (flop::Expired &) { solver->discard(); return 0; }
  catch (...) { solver->discard(); return -1; }
}
extern "C" void hunl_flop_snapshot(void *handle, int id, double *policy,
    double *regrets, double *averages, uint64_t *regret_visits, uint64_t *average_visits) {
  auto solver = static_cast<flop::Solver *>(handle); auto table = solver->tables.at(id);
  for (int bucket = 0; bucket < solver->B; ++bucket) {
    auto offset = table.offset + int64_t(bucket) * table.actions; double mass = 0.;
    for (int a = 0; a < table.actions; ++a) mass += solver->average[offset + a];
    for (int a = 0; a < table.actions; ++a) {
      int index = bucket * table.actions + a;
      policy[index] = mass > 0 ? solver->average[offset + a] / mass : solver->prior[offset + a];
      regrets[index] = solver->regret[offset + a]; averages[index] = solver->average[offset + a];
    }
    auto row = int64_t(id) * solver->B + bucket;
    regret_visits[bucket] = solver->regret_visits[row]; average_visits[bucket] = solver->average_visits[row];
  }
}
extern "C" void hunl_flop_stats(void *handle, uint64_t *out) {
  auto solver = static_cast<flop::Solver *>(handle);
  out[0] = solver->rounds; out[1] = solver->samples; out[2] = solver->leaf_requests;
  out[3] = solver->aborts; out[4] = solver->pool.peak.load(); out[5] = solver->pool.jobs.load();
  out[6] = solver->prepared_nodes; out[7] = std::max(solver->peak_bytes, solver->base_bytes + solver->pending_bytes.load());
  out[8] = solver->staged ? 1 : 0; out[9] = solver->tables.size();
}

extern "C" void hunl_flop_support(void *handle, int id, double *rw, double *rw2,
                                  double *aw, double *aw2) {
  auto solver = static_cast<flop::Solver *>(handle);
  for (int bucket = 0; bucket < solver->B; ++bucket) {
    auto row = int64_t(id) * solver->B + bucket;
    rw[bucket] = solver->regret_weight[row]; rw2[bucket] = solver->regret_weight2[row];
    aw[bucket] = solver->average_weight[row]; aw2[bucket] = solver->average_weight2[row];
  }
}
