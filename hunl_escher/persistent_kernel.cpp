// Full-private-range public-tree traversal. No live private cards enter this ABI.
// Compiled as a small C ABI library; ctypes calls release the Python GIL.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {
using Vec = std::vector<double>;
struct Expired {};
struct Solver {
  const int64_t *nodes;  // kind, actor/folder, kernel, child_start, count, slot, spent0, spent1
  const int32_t *children, *cards, *groups, *ranks;
  const uint8_t *valid;
  const double *sigma;
  double *delta, *average;
  int H, player, best_response;
  double importance;
  std::chrono::steady_clock::time_point end;

  void check() { if (std::chrono::steady_clock::now() >= end) throw Expired(); }
  Vec terminal(int k, const Vec &opponent, int folder, double spent0, double spent1) {
    check();
    const auto *ok = valid + k * H;
    Vec w(H), by_card(52, 0.0), result(H, 0.0);
    double total = 0.;
    for (int i=0;i<H;++i) if(ok[i]) {
      w[i]=opponent[i]; total += w[i];
      by_card[cards[2*i]] += w[i]; by_card[cards[2*i+1]] += w[i];
    }
    const double own=(player==0 ? spent0 : spent1)/100.;
    const double other=(player==0 ? spent1 : spent0)/100.;
    if (folder>=0) {
      const double payoff = folder==player ? -own : other;
      for(int i=0;i<H;++i) if(ok[i])
        result[i]=payoff*(total-by_card[cards[2*i]]-by_card[cards[2*i+1]]+w[i]);
      return result;
    }
    const int R=ranks[k];
    if(R<=0) throw std::runtime_error("showdown without complete board");
    const auto *g=groups+k*H;
    Vec counts(R,0.), card_counts(52*R,0.), prefix(R+1,0.), card_prefix(52*(R+1),0.);
    for(int i=0;i<H;++i) if(ok[i]) {
      counts[g[i]]+=w[i]; card_counts[cards[2*i]*R+g[i]]+=w[i];
      card_counts[cards[2*i+1]*R+g[i]]+=w[i];
    }
    for(int r=0;r<R;++r) prefix[r+1]=prefix[r]+counts[r];
    for(int c=0;c<52;++c) for(int r=0;r<R;++r)
      card_prefix[c*(R+1)+r+1]=card_prefix[c*(R+1)+r]+card_counts[c*R+r];
    for(int i=0;i<H;++i) if(ok[i]) {
      int a=cards[2*i],b=cards[2*i+1],r=g[i];
      double weaker=prefix[r]-card_prefix[a*(R+1)+r]-card_prefix[b*(R+1)+r];
      double equal=counts[r]-card_counts[a*R+r]-card_counts[b*R+r]+w[i];
      double mass=total-by_card[a]-by_card[b]+w[i];
      result[i]=other*weaker-own*(mass-weaker-equal)+(other-own)*.5*equal;
    }
    return result;
  }

  Vec walk(int id, const Vec &own, const Vec &opponent, double chance) {
    check();
    const auto *n=nodes+8*id;
    int kind=n[0], actor=n[1], kernel=n[2], start=n[3], A=n[4];
    int64_t slot=n[5];
    if(kind==0) {
      Vec result=terminal(kernel,opponent,actor,n[6],n[7]);
      for(double &v:result) v*=chance;
      return result;
    }
    if(kind==2) {
      Vec next_own(own), next_opponent(opponent);
      const auto *ok=valid+kernel*H;
      for(int i=0;i<H;++i) {next_own[i]*=ok[i]; next_opponent[i]*=ok[i];}
      return walk(children[start],next_own,next_opponent,chance*importance);
    }
    Vec result(H,0.);
    if(actor==player) {
      std::vector<Vec> values; values.reserve(A);
      for(int a=0;a<A;++a) {
        Vec next(own);
        for(int i=0;i<H;++i) next[i]*=sigma[slot+int64_t(i)*A+a];
        values.push_back(walk(children[start+a],next,opponent,chance));
      }
      for(int i=0;i<H;++i) {
        double expected=0.;
        for(int a=0;a<A;++a) expected+=sigma[slot+int64_t(i)*A+a]*values[a][i];
        result[i]=expected;
        if(best_response && kind!=3) for(int a=0;a<A;++a) result[i]=std::max(result[i],values[a][i]);
        for(int a=0;a<A;++a) {
          int64_t j=slot+int64_t(i)*A+a;
          delta[j]=values[a][i]-expected;
          average[j]=own[i]*sigma[j];
        }
      }
    } else {
      for(int a=0;a<A;++a) {
        Vec next(opponent);
        for(int i=0;i<H;++i) next[i]*=sigma[slot+int64_t(i)*A+a];
        Vec child=walk(children[start+a],own,next,chance);
        for(int i=0;i<H;++i) result[i]+=child[i];
      }
    }
    return result;
  }
};
}

extern "C" int hunl_persistent_walk(
  const int64_t *nodes, const int32_t *children, const int32_t *cards,
  const int32_t *groups, const int32_t *ranks, const uint8_t *valid,
  const double *sigma, const double *own, const double *opponent,
  int hands, int player, int best_response, double importance, double seconds,
  double *delta, double *average, double *value) {
  try {
    Solver solver{nodes,children,cards,groups,ranks,valid,sigma,delta,average,
                  hands,player,best_response,importance,
                  std::chrono::steady_clock::now()+std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                    std::chrono::duration<double>(std::max(0.,seconds)))};
    Vec result=solver.walk(0,Vec(own,own+hands),Vec(opponent,opponent+hands),1.);
    std::copy(result.begin(),result.end(),value);
    return 0;
  } catch(const Expired &) {return 1;}
    catch(...) {return 2;}
}
