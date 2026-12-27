// Private DSO. Reuse the exact compiled river game and alternating CFR+ updates.
#include "combined_kernel.cpp"

using namespace combined;

// The hidden root has a regular v2 component and a protection component.
// An opponent holding on the latter branch may take its inherited CF value
// instead of entering play. No node in the betting tree observes this choice.
// Input rows: opponent prior, safeguard prior, inherited CFV. Published rows:
// opt-out regret, enter regret, cumulative probability of entering.
extern "C" int hunl_continual_run(void *handle, const int32_t *cards, int n, int count,
    double seconds, int64_t *out, int abort_seat, int abort_card, int hero,
    const double *input, double risk, double *state) {
  auto &e = *static_cast<Engine*>(handle);
  out[0]=0; out[1]=-1;
  e.end=std::chrono::steady_clock::now()+std::chrono::duration_cast<std::chrono::steady_clock::duration>(
    std::chrono::duration<double>(std::max(0.,seconds)));
  if (e.street!=3 || n!=1 || cards[0]!=52 || !e.plans[52] || hero<0 || hero>1 ||
      !(risk>=0. && risk<=1.) || e.sampled_mode || e.discounted) return 2;
  const int H=e.H, rival=1-hero;
  auto mixed=e.root_reach.data()+rival*H;
  // root_own affects strategy averaging only. Restore the original mask even
  // on an interrupted walk. All published banks remain usable after a cancel.
  struct Restore {
    Engine &e;
    Vec valid;
    double *mixed;
    const double *original;
    ~Restore() {
      std::copy(valid.begin(),valid.end(),e.root_own.begin());
      std::copy(original,original+e.H,mixed);
    }
  };
  try {
    Restore root{e,e.root_own,mixed,input};
    Vec next(3*H), own(H);
    e.plan=e.plans[52].get();
    for(int iter=0;iter<count;++iter) {
      e.check();++e.attempts;e.t=e.rounds+1;
      e.weight=e.t>uint64_t(e.average_delay)?e.t-e.average_delay:0;
      ++e.card_started;
      for(int i=0;i<H;++i) {
        double total=state[i]+state[H+i];
        double enter=total>0. ? state[H+i]/total : .5;
        double normal=(1.-risk)*input[i], guard=risk*input[H+i];
        mixed[i]=normal+guard*enter;
        own[i]=(normal+guard)>0. ? root.valid[i]*mixed[i]/(normal+guard) : 0.;
        next[2*H+i]=enter;
      }
      for(int seat=0;seat<2;++seat) {
        const auto &weights=seat==rival ? own : root.valid;
        std::copy(weights.begin(),weights.end(),e.root_own.begin());
        e.walk(seat);
        if(seat==abort_seat)throw Expired();
        if(seat==rival) {
          // Both payoffs already integrate the same hero reach with blockers.
          // Neither is multiplied by the rival's own probability of entering.
          auto play=e.value(0);
          for(int i=0;i<H;++i) {
            double p=next[2*H+i], gain=play[i]-input[2*H+i];
            if(!std::isfinite(gain))throw Nonfinite();
            next[i]=std::max(0.,state[i]-p*gain);
            next[H+i]=std::max(0.,state[H+i]+(1.-p)*gain);
            next[2*H+i]=state[2*H+i]+p;
            if(!std::isfinite(next[i]+next[H+i]+next[2*H+i]))throw Nonfinite();
          }
        }
      }
      ++e.card_finished;
      if(abort_card==0 || abort_card==48)throw Expired();
      e.check();
      auto started=std::chrono::steady_clock::now();
      std::copy(next.begin(),next.end(),state);
      e.live_bank=1-e.live_bank;++e.rounds;++out[0];++e.boards[52];
      e.commit_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now()-started).count();
    }
    return 0;
  }catch(const Expired&){return 1;}catch(const Nonfinite&){return 4;}catch(...){return 2;}
}
