// Build the *unchanged* v1/v2 engine into this separate library. All of a
// robust solve's handles, threads, table storage and walks live in this DSO.
#include "combined_kernel.cpp"
#include <array>

using namespace combined;
using Four = std::array<double,4>;

// The opponent walk returns a value for every opponent holding, conditional
// only on hero reach. Dotting it with each of four priors therefore prices
// all scenarios without any extra traversal. The selector is a minimizing
// player at the root (maximizing opponent utility). It never sees either hand.
// State = 4 selector regrets, 4 cumulative probabilities, 4 last opponent EVs.
extern "C" int hunl_multi_run(void *handle, const int32_t *cards, int n, int count,
    double seconds, int64_t *out, int abort_seat, int abort_card,
    const double *ranges, int hero, double joint, double risk, double *state) {
  auto &e = *static_cast<Engine*>(handle);
  e.end = std::chrono::steady_clock::now() +
    std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(std::max(0.,seconds)));
  out[0]=0; out[1]=-1;
  try {
    if (e.sampled_mode || hero<0 || hero>1 || !(joint>0.) || !(risk>=0. && risk<=1.)
        || n!=(e.street==2 ? 48 : 1) || (e.street==2 && !e.discounted)) return 2;
    for (int j=0;j<n;++j) {
      if (cards[j]<0 || cards[j]>=53 || !e.plans[cards[j]] || (j && cards[j-1]>=cards[j])) return 2;
    }
    int rival=1-hero;
    auto mixed=e.root_reach.data()+rival*e.H;
    Vec cf(e.H);
    for (int iter=0;iter<count;++iter) {
      e.check();
      ++e.attempts;
      e.t=e.rounds+1;
      e.weight=e.t>uint64_t(e.average_delay) ? e.t-e.average_delay : 0;
      Four prob{}, ev{}, next{};
      double mass=0.;
      for (int k=0;k<4;++k) mass+=std::max(0.,state[k]);
      for (int k=0;k<4;++k) prob[k]=mass>0. ? std::max(0.,state[k])/mass : .25;

      // Each input prior has the same compatible joint mass. Preserve the
      // central prior exactly for identical scenarios, including at risk=0.
      for (int i=0;i<e.H;++i) {
        double diff=0.;
        for (int k=1;k<4;++k) diff+=prob[k]*(ranges[k*e.H+i]-ranges[i]);
        mixed[i]=std::max(0.,ranges[i]+risk*diff);
        cf[i]=0.;
      }
      for (int j=0;j<n;++j) {
        e.check(); e.plan=e.plans[cards[j]].get(); ++e.card_started;
        for (int seat=0;seat<2;++seat) {
          e.walk(seat);
          if (seat==abort_seat) throw Expired();
          if (seat==rival) {
            auto values=e.value(0);
            for (int i=0;i<e.H;++i) cf[i]+=values[i];
          }
        }
        ++e.card_finished;
        if (j==abort_card) throw Expired();
      }
      if (e.street==2) e.stage_turn<true>();
      double mean=0.;
      for (int k=0;k<4;++k) {
        for (int i=0;i<e.H;++i) ev[k]+=cf[i]*ranges[k*e.H+i];
        ev[k]/=n*joint;
        mean+=prob[k]*ev[k];
      }
      double past=double(e.t-1)*std::sqrt(double(e.t-1));
      for (int k=0;k<4;++k) {
        double d=std::abs(ev[k]-mean)<1.e-12 ? 0. : risk*(ev[k]-mean);
        next[k]=e.street==2 ? state[k]*(state[k]>0. ? past/(past+1.) : .5)+d
                            : std::max(0.,state[k]+d);
        if (!std::isfinite(next[k]) || !std::isfinite(ev[k])) throw Nonfinite();
      }
      if (abort_card==48) throw Expired();
      e.check();
      // Cancellation before this point leaves both players AND selector intact.
      auto start=std::chrono::steady_clock::now();
      for (int k=0;k<4;++k) {
        state[k]=next[k]; state[4+k]+=prob[k]; state[8+k]=ev[k];
      }
      e.live_bank=1-e.live_bank; ++e.rounds; ++out[0];
      for (int j=0;j<n;++j) ++e.boards[cards[j]];
      e.commit_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-start).count();
    }
    return 0;
  } catch (const Expired&) {return 1;} catch (const Nonfinite&) {return 4;} catch (...) {return 2;}
}
