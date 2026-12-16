// Exact, full-private-range CFR traversal with parallel independent public nodes.
// All strategy arrays are read-only. Updates are staged outside live tables.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using Vec = std::vector<double>;
struct Expired {};
class Pool {
  std::vector<std::thread> workers;
  std::deque<std::function<void()>> queue;
  std::mutex mutex;
  std::condition_variable ready;
  bool stopping = false;
public:
  int size;
  std::atomic<uint64_t> active{0}, peak_active{0}, jobs{0};
  explicit Pool(int n): size(n) {
    if(n < 1 || n > 256) throw std::invalid_argument("invalid thread count");
    if(n == 1) return;
    try {
      for(int i=0;i<n;++i) workers.emplace_back([this]{
        for(;;) {
          std::function<void()> f;
          { std::unique_lock<std::mutex> lock(mutex);
            ready.wait(lock,[this]{return stopping || !queue.empty();});
            if(stopping && queue.empty()) return;
            f=std::move(queue.front()); queue.pop_front(); }
          uint64_t now=active.fetch_add(1)+1, peak=peak_active.load();
          while(peak<now && !peak_active.compare_exchange_weak(peak,now)) {}
          f();jobs.fetch_add(1);active.fetch_sub(1);
        }
      });
    } catch(...) {
      {std::lock_guard<std::mutex> lock(mutex);stopping=true;}
      ready.notify_all();
      for(auto &w:workers) w.join();
      throw;
    }
  }
  ~Pool() {
    {std::lock_guard<std::mutex> lock(mutex); stopping=true;}
    ready.notify_all();
    for(auto &w:workers) w.join();
  }
  void each(int count, const std::function<void(int)> &f) {
    if(size==1) {peak_active.store(1);for(int i=0;i<count;++i) {f(i);jobs.fetch_add(1);} return;}
    if(count==0) return;
    struct Batch {
      std::atomic<int> next{0}; int remaining;
      std::mutex mutex; std::condition_variable done; std::exception_ptr error;
      explicit Batch(int n):remaining(n){}
    };
    int chunks=std::min(size,count);
    auto b=std::make_shared<Batch>(chunks);
    {std::lock_guard<std::mutex> lock(mutex);
      for(int j=0;j<chunks;++j) queue.emplace_back([b,count,f]{
        try {for(int i=b->next.fetch_add(1);i<count;i=b->next.fetch_add(1)) f(i);}
        catch(...) {std::lock_guard<std::mutex> lock(b->mutex); b->error=std::current_exception();}
        {std::lock_guard<std::mutex> lock(b->mutex); --b->remaining;}
        b->done.notify_one();
      });
    }
    ready.notify_all();
    std::unique_lock<std::mutex> lock(b->mutex);
    b->done.wait(lock,[&b]{return b->remaining==0;});
    if(b->error) std::rethrow_exception(b->error);
  }
};

struct Solver {
  Pool &pool;
  const int64_t *nodes;
  const int32_t *children, *cards, *groups, *ranks, *order, *starts;
  const uint8_t *valid;
  const double *sigma;
  double *delta, *average, *workspace, *chance;
  int N,H,player,best_response,depths;
  double importance;
  std::chrono::steady_clock::time_point end;
  void check() const {if(std::chrono::steady_clock::now()>=end) throw Expired();}
  double *own(int id) {return workspace+int64_t(id)*H;}
  double *opponent(int id) {return workspace+int64_t(N+id)*H;}
  double *value(int id) {return workspace+int64_t(2*N+id)*H;}
  void terminal(int id) {
    check();
    auto n=nodes+8*id; int k=n[2], folder=n[1];
    const auto *ok=valid+k*H;
    auto op=opponent(id); auto out=value(id);
    // Each native pool thread reuses its terminal scratch arrays.
    thread_local Vec w,by_card,counts,card_counts,prefix,card_prefix;
    w.assign(H,0.); by_card.assign(52,0.);
    double total=0.;
    for(int i=0;i<H;++i) if(ok[i]) {
      w[i]=op[i];total+=w[i];by_card[cards[2*i]]+=w[i];by_card[cards[2*i+1]]+=w[i];
    }
    double mine=n[6+player]/100., other=n[7-player]/100.;
    if(folder>=0) {
      double payoff=folder==player ? -mine : other;
      for(int i=0;i<H;++i) out[i]=ok[i] ? chance[id]*payoff*
        (total-by_card[cards[2*i]]-by_card[cards[2*i+1]]+w[i]) : 0.;
      return;
    }
    int R=ranks[k]; if(R<=0) throw std::runtime_error("showdown without river");
    auto g=groups+k*H;
    counts.assign(R,0.);card_counts.assign(52*R,0.);
    prefix.assign(R+1,0.);card_prefix.assign(52*(R+1),0.);
    for(int i=0;i<H;++i) if(ok[i]) {
      counts[g[i]]+=w[i];card_counts[cards[2*i]*R+g[i]]+=w[i];
      card_counts[cards[2*i+1]*R+g[i]]+=w[i];
    }
    for(int r=0;r<R;++r) prefix[r+1]=prefix[r]+counts[r];
    for(int c=0;c<52;++c) for(int r=0;r<R;++r)
      card_prefix[c*(R+1)+r+1]=card_prefix[c*(R+1)+r]+card_counts[c*R+r];
    for(int i=0;i<H;++i) {
      if(!ok[i]) {out[i]=0.;continue;}
      int a=cards[2*i],b=cards[2*i+1],r=g[i];
      double weaker=prefix[r]-card_prefix[a*(R+1)+r]-card_prefix[b*(R+1)+r];
      double equal=counts[r]-card_counts[a*R+r]-card_counts[b*R+r]+w[i];
      double mass=total-by_card[a]-by_card[b]+w[i];
      out[i]=chance[id]*(other*weaker-mine*(mass-weaker-equal)+(other-mine)*.5*equal);
    }
  }
  void propagate(int id) {
    check(); auto n=nodes+8*id; int kind=n[0], actor=n[1],A=n[4];
    if(kind==0) return;
    auto srcown=own(id);auto srcop=opponent(id);
    for(int a=0;a<A;++a) {
      int child=children[n[3]+a];auto dstown=own(child);auto dstop=opponent(child);
      chance[child]=chance[id]*(kind==2 ? importance : 1.);
      for(int i=0;i<H;++i) {
        if(kind==2) {double mask=valid[n[2]*H+i];dstown[i]=srcown[i]*mask;dstop[i]=srcop[i]*mask;}
        else {double p=sigma[n[5]+int64_t(i)*A+a];
          dstown[i]=srcown[i]*(actor==player?p:1.);dstop[i]=srcop[i]*(actor!=player?p:1.);}
      }
    }
  }
  void combine(int id) {
    check();auto n=nodes+8*id;int kind=n[0],actor=n[1],A=n[4];auto out=value(id);
    if(kind==0) {terminal(id);return;}
    if(kind==2) {std::copy(value(children[n[3]]),value(children[n[3]])+H,out);return;}
    for(int i=0;i<H;++i) {
      double expected=0.;
      for(int a=0;a<A;++a) expected+=value(children[n[3]+a])[i]*
        (actor==player ? sigma[n[5]+int64_t(i)*A+a] : 1.);
      out[i]=expected;
      if(actor==player) for(int a=0;a<A;++a) {
        int64_t j=n[5]+int64_t(i)*A+a; double child=value(children[n[3]+a])[i];
        if(best_response && kind!=3) out[i]=std::max(out[i],child);
        delta[j]=child-expected;average[j]=own(id)[i]*sigma[j];
      }
    }
  }
  void run(const double *root_own,const double *root_op,double *result) {
    check();std::copy(root_own,root_own+H,own(0));std::copy(root_op,root_op+H,opponent(0));chance[0]=1.;
    for(int d=0;d<depths;++d) pool.each(starts[d+1]-starts[d],[&,d](int j){propagate(order[starts[d]+j]);});
    for(int d=depths-1;d>=0;--d) pool.each(starts[d+1]-starts[d],[&,d](int j){combine(order[starts[d]+j]);});
    check();std::copy(value(0),value(0)+H,result);
  }
};
}

extern "C" void *hunl_parallel_create(int threads) {try{return new Pool(threads);}catch(...){return nullptr;}}
extern "C" void hunl_parallel_destroy(void *handle) {delete static_cast<Pool*>(handle);}
extern "C" void hunl_parallel_stats(void *handle,uint64_t *out) {
  auto pool=static_cast<Pool*>(handle);out[0]=pool->peak_active.load();out[1]=pool->jobs.load();
}
extern "C" int hunl_parallel_walk(void *handle,
 const int64_t *nodes,const int32_t *children,const int32_t *cards,
 const int32_t *groups,const int32_t *ranks,const uint8_t *valid,
 const int32_t *order,const int32_t *starts,const double *sigma,
 const double *own,const double *opponent,int node_count,int hands,int depths,
 int player,int best_response,double importance,double seconds,
 double *delta,double *average,double *workspace,double *chance,double *result) {
  try {
    Solver solver{*static_cast<Pool*>(handle),nodes,children,cards,groups,ranks,order,starts,valid,
      sigma,delta,average,workspace,chance,node_count,hands,player,best_response,depths,importance,
      std::chrono::steady_clock::now()+std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(std::max(0.,seconds)))};
    solver.run(own,opponent,result);return 0;
  } catch(const Expired&) {return 1;} catch(...) {return 2;}
}
