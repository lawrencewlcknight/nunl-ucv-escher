// Combined resident full-range learning: exact 48-card frozen-profile turn
// sweeps and alternating river CFR+. One global bank flip commits a whole
// two-seat update, without copying learning tables. Public trees and scratch
// survive rounds; a bounded worker team adapts participation and task grain.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace combined {
using Vec = std::vector<double>;
struct Expired {};
struct Nonfinite {};

// One reusable dispatch, no per-node queue/function allocation. The calling
// thread participates, so the total number of active compute threads is n.
class Pool {
  std::vector<std::thread> workers;
  std::mutex mutex;
  std::condition_variable ready, done;
  bool stopping = false;
  uint64_t generation = 0;
  int remaining = 0, count = 0, participants = 1, grain = 1;
  std::atomic<int> next{0};
  std::function<void(int)> work;
  std::exception_ptr error;
  void execute() {
    uint64_t completed=0;
    int begin=next.fetch_add(grain);
    if(begin>=count)return; // Awakened but unassigned threads are not active work.
    auto current=active.fetch_add(1)+1, maximum=peak.load();
    while(maximum<current && !peak.compare_exchange_weak(maximum,current)) {}
    try {
      for(;begin<count;begin=next.fetch_add(grain))
        for(int i=begin;i<std::min(count,begin+grain);++i){work(i);++completed;}
    } catch(...) {
      next.store(count);
      std::lock_guard<std::mutex> lock(mutex);
      if(!error) error=std::current_exception();
    }
    jobs.fetch_add(completed);active.fetch_sub(1);
  }
public:
  int size;
  std::atomic<uint64_t> active{0}, peak{0}, jobs{0}, dispatches{0}, wait_ns{0}, local_calls{0};
  explicit Pool(int n):size(n) {
    if(n<1 || n>16) throw std::invalid_argument("threads outside 1..16");
    try {
      for(int i=1;i<n;++i) workers.emplace_back([this,i]{
        uint64_t seen=0;
        for(;;) {
          {std::unique_lock<std::mutex> lock(mutex);
            ready.wait(lock,[&]{return stopping || generation!=seen;});
            if(stopping) return;
            seen=generation;
            if(i>=participants)continue;}
          execute();
          {std::lock_guard<std::mutex> lock(mutex);--remaining;}
          done.notify_one();
        }
      });
    } catch(...) {
      {std::lock_guard<std::mutex> lock(mutex);stopping=true;}
      ready.notify_all();for(auto &w:workers)w.join();throw;
    }
  }
  void shutdown() {
    {std::lock_guard<std::mutex> lock(mutex);stopping=true;}
    ready.notify_all();for(auto &w:workers)if(w.joinable())w.join();
  }
  ~Pool() {shutdown();}
  template<class F> void each(int n,F f,uint64_t units=UINT64_MAX) {
    if(!n)return;
    // A task must contain useful arithmetic before paying dispatch/barrier
    // overhead. Terminal contractions advertise their larger work explicitly.
    int useful=units==UINT64_MAX?size:int(std::min<uint64_t>(size,std::max<uint64_t>(1,units/2048)));
    int selected=std::min({size,n,useful});
    if(selected==1) {
      local_calls.fetch_add(1);peak.store(std::max<uint64_t>(1,peak.load()));
      for(int i=0;i<n;++i)f(i);
      jobs.fetch_add(n);return;
    }
    {std::lock_guard<std::mutex> lock(mutex);
      count=n;participants=selected;grain=std::max(1,n/(selected*4));
      next.store(0);error=nullptr;work=f;
      remaining=selected-1;++generation;dispatches.fetch_add(1);}
    ready.notify_all();execute();
    auto waiting=std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(mutex);
    done.wait(lock,[&]{return remaining==0;});
    wait_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-waiting).count());
    work=nullptr;
    if(error)std::rethrow_exception(error);
  }
};

struct Table {
  int H,A,actor;
  int64_t size;
  Vec data; // default, bank A regret/sum, profile, bank B regret/sum
  int *live_bank;
  bool *sampled_mode;
  int local_bank=0;
  uint64_t sweeps=0,average_sweeps=0;
  uint64_t accumulated_epoch=0,profile_epoch=0;
  Table(int h,int a,int p,const double *d,const double *r,const double *s,int *bank,bool *sampled):
    H(h),A(a),actor(p),size(int64_t(h)*a),data(6*size,0.),live_bank(bank),sampled_mode(sampled) {
    std::copy(d,d+size,def());std::copy(r,r+size,regret());std::copy(s,s+size,sum());
  }
  double *def(){return data.data();}
  int bank()const{return *sampled_mode?local_bank:*live_bank;}
  double *regret(){return data.data()+(bank()?4:1)*size;}
  double *sum(){return data.data()+(bank()?5:2)*size;}
  double *sigma(){return data.data()+3*size;}
  double *staged_regret(){return data.data()+(bank()?1:4)*size;}
  double *staged_sum(){return data.data()+(bank()?2:5)*size;}
  void match(int begin,int end,bool provisional) {
    auto r=provisional?staged_regret():regret();auto p=sigma();
    for(int i=begin;i<end;++i) {
      int64_t j=int64_t(i)*A;double mass=0.;
      for(int a=0;a<A;++a)mass+=std::max(r[j+a],0.);
      if(!std::isfinite(mass))throw Nonfinite();
      for(int a=0;a<A;++a)p[j+a]=mass>0?std::max(r[j+a],0.)/mass:def()[j+a];
    }
  }
};
struct Tile {int node,begin,end;};
struct Plan {
  const int64_t *nodes;
  const int32_t *children,*cards,*groups,*ranks;
  const uint8_t *valid;
  int N,H,depths;
  std::vector<Table*> table; // public node -> shared information-set table
  std::vector<Table*> decisions;
  std::vector<Tile> staging;
  std::vector<std::vector<Tile>> forward,backward;
  std::vector<uint64_t> forward_work,backward_work;
  uint64_t bytes()const {
    uint64_t n=sizeof(*this)+table.capacity()*sizeof(Table*)+decisions.capacity()*sizeof(Table*)+staging.capacity()*sizeof(Tile);
    n+=(forward.capacity()+backward.capacity())*sizeof(std::vector<Tile>);
    n+=(forward_work.capacity()+backward_work.capacity())*sizeof(uint64_t);
    for(auto &v:forward)n+=v.capacity()*sizeof(Tile);
    for(auto &v:backward)n+=v.capacity()*sizeof(Tile);
    return n;
  }
};
struct Engine {
  Pool pool;
  int H,street,average_delay,live_bank=0;
  bool sampled_mode=false,discounted=false;
  Vec root_own,root_reach,workspace,chance;
  std::vector<std::unique_ptr<Table>> tables;
  std::unique_ptr<Plan> plans[53];
  uint64_t rounds=0,boards[53]={0},table_allocations=0,workspace_allocations=0;
  uint64_t forward_ns=0,backward_ns=0,commit_ns=0,staging_ns=0,attempts=0;
  uint64_t card_started=0,card_finished=0,seat_finished=0;
  std::vector<Tile> staging_tiles;
  int player=0;
  uint64_t t=0,weight=0;
  Plan *plan=nullptr;
  std::chrono::steady_clock::time_point end;
  explicit Engine(int threads,int hands,int st,int delay,const double *own,const double *reach):
    pool(threads),H(hands),street(st),average_delay(delay),root_own(own,own+hands),
    root_reach(reach,reach+2*hands) {}
  void check() const {if(std::chrono::steady_clock::now()>=end)throw Expired();}
  double *own(int id){return workspace.data()+int64_t(id)*H;}
  double *opponent(int id){return workspace.data()+int64_t(plan->N+id)*H;}
  double *value(int id){return workspace.data()+int64_t(2*plan->N+id)*H;}
  uint64_t bytes()const {
    uint64_t n=sizeof(*this)+(root_own.capacity()+root_reach.capacity()+workspace.capacity()+chance.capacity())*8;
    n+=tables.capacity()*sizeof(std::unique_ptr<Table>)+staging_tiles.capacity()*sizeof(Tile);
    for(auto &a:tables)n+=sizeof(Table)+a->data.capacity()*8;
    for(auto &p:plans)if(p)n+=p->bytes();
    return n;
  }
  int add_table(int A,int actor,const double *d,const double *r,const double *s) {
    // Allocate all potentially failing storage before publishing the table.
    // A failed registration must not leave an untracked native table behind.
    auto table=std::make_unique<Table>(H,A,actor,d,r,s,&live_bank,&sampled_mode);
    const size_t tiles=(H+511)/512;
    if(staging_tiles.size()+tiles>staging_tiles.capacity())
      staging_tiles.reserve(std::max(staging_tiles.size()+tiles,staging_tiles.capacity()*2));
    if(tables.size()==tables.capacity())tables.reserve(std::max<size_t>(1,tables.capacity()*2));
    int index=int(tables.size());
    tables.emplace_back(std::move(table));
    for(int begin=0;begin<H;begin+=512)staging_tiles.push_back({index,begin,std::min(H,begin+512)});
    ++table_allocations;
    return index;
  }
  void add_plan(int card,const int64_t *nodes,const int32_t *children,const int32_t *cards,
      const int32_t *groups,const int32_t *ranks,const uint8_t *valid,
      const int32_t *order,const int32_t *starts,const int32_t *ids,int N,int depths) {
    if(card<0||card>=53||plans[card])throw std::invalid_argument("invalid plan");
    auto p=std::make_unique<Plan>();
    p->nodes=nodes;p->children=children;p->cards=cards;p->groups=groups;p->ranks=ranks;
    p->valid=valid;p->N=N;p->H=H;p->depths=depths;p->table.resize(N,nullptr);
    p->forward.resize(depths);p->backward.resize(depths);
    p->forward_work.resize(depths,0);p->backward_work.resize(depths,0);
    for(int i=0;i<N;++i)if(nodes[8*i]==1) {
      if(ids[i]<0 || size_t(ids[i])>=tables.size())throw std::invalid_argument("unknown table");
      p->table[i]=tables[ids[i]].get();p->decisions.push_back(p->table[i]);
      for(int begin=0;begin<H;begin+=512)p->staging.push_back({i,begin,std::min(H,begin+512)});
    }
    for(int d=0;d<depths;++d) {
      int count=starts[d+1]-starts[d];
      // Narrow levels split hands, broad levels coalesce all hands per node.
      // Coalesce broad levels and avoid creating tiny hand tiles at narrow
      // levels. Enough tiles remain for the useful worker count below.
      int tile=(pool.size>1 && count<pool.size)?std::max(256,(H+pool.size-1)/pool.size):H;
      for(int j=starts[d];j<starts[d+1];++j) {
        int id=order[j];bool terminal=nodes[8*id]==0;
        uint64_t units=uint64_t(H)*std::max<int64_t>(1,nodes[8*id+4]);
        p->forward_work[d]+=terminal?0:units;
        p->backward_work[d]+=terminal?uint64_t(H)*100:units;
        if(terminal)p->backward[d].push_back({id,0,H});
        else for(int begin=0;begin<H;begin+=tile) {
          Tile a{id,begin,std::min(H,begin+tile)};
          p->forward[d].push_back(a);p->backward[d].push_back(a);
        }
      }
    }
    auto need=size_t(3)*N*H;
    if(workspace.size()<need){workspace.resize(need);++workspace_allocations;}
    if(chance.size()<size_t(N))chance.resize(N);
    plans[card]=std::move(p);
  }
  void terminal(int id) {
    check();auto n=plan->nodes+8*id;int k=n[2],folder=n[1];
    auto ok=plan->valid+k*H;auto cards=plan->cards;auto op=opponent(id);auto out=value(id);
    thread_local Vec w,by_card,counts,card_counts,prefix,card_prefix;
    w.assign(H,0.);by_card.assign(52,0.);double total=0.;
    for(int i=0;i<H;++i)if(ok[i]) {
      w[i]=op[i];total+=w[i];by_card[cards[2*i]]+=w[i];by_card[cards[2*i+1]]+=w[i];
    }
    double mine=n[6+player]/100.,other=n[7-player]/100.;
    if(folder>=0) {
      double payoff=folder==player?-mine:other;
      for(int i=0;i<H;++i)out[i]=ok[i]?chance[id]*payoff*
        (total-by_card[cards[2*i]]-by_card[cards[2*i+1]]+w[i]):0.;
      return;
    }
    int R=plan->ranks[k];if(R<=0)throw std::runtime_error("showdown without river");
    auto g=plan->groups+k*H;
    counts.assign(R,0.);card_counts.assign(52*R,0.);
    prefix.assign(R+1,0.);card_prefix.assign(52*(R+1),0.);
    for(int i=0;i<H;++i)if(ok[i]) {
      counts[g[i]]+=w[i];card_counts[cards[2*i]*R+g[i]]+=w[i];
      card_counts[cards[2*i+1]*R+g[i]]+=w[i];
    }
    for(int r=0;r<R;++r)prefix[r+1]=prefix[r]+counts[r];
    for(int c=0;c<52;++c)for(int r=0;r<R;++r)
      card_prefix[c*(R+1)+r+1]=card_prefix[c*(R+1)+r]+card_counts[c*R+r];
    for(int i=0;i<H;++i) {
      if(!ok[i]){out[i]=0.;continue;}
      int a=cards[2*i],b=cards[2*i+1],r=g[i];
      double weaker=prefix[r]-card_prefix[a*(R+1)+r]-card_prefix[b*(R+1)+r];
      double equal=counts[r]-card_counts[a*R+r]-card_counts[b*R+r]+w[i];
      double mass=total-by_card[a]-by_card[b]+w[i];
      out[i]=chance[id]*(other*weaker-mine*(mass-weaker-equal)+(other-mine)*.5*equal);
    }
  }
  void propagate(const Tile &tile) {
    check();int id=tile.node;auto n=plan->nodes+8*id;
    int kind=n[0],actor=n[1],A=n[4];auto tab=plan->table[id];
    if(kind==1 && ((street==2 && player==0 && tab->profile_epoch!=attempts) ||
                    (street==3 && (player==0 || actor==0))))
      tab->match(tile.begin,tile.end,player==1);
    auto srcown=own(id),srcop=opponent(id);
    for(int a=0;a<A;++a) {
      int child=plan->children[n[3]+a];auto dstown=own(child),dstop=opponent(child);
      // Every tile uses the same chance weight, only tile zero writes it.
      if(tile.begin==0)chance[child]=chance[id]*(kind==2?48./44.:1.);
      for(int i=tile.begin;i<tile.end;++i) {
        if(kind==2) {double mask=plan->valid[n[2]*H+i];dstown[i]=srcown[i]*mask;dstop[i]=srcop[i]*mask;}
        else {double p=tab->sigma()[int64_t(i)*A+a];
          dstown[i]=srcown[i]*(actor==player?p:1.);dstop[i]=srcop[i]*(actor!=player?p:1.);}
      }
    }
  }
  void combine(const Tile &tile) {
    check();int id=tile.node;auto n=plan->nodes+8*id;
    int kind=n[0],actor=n[1],A=n[4];auto out=value(id);
    if(kind==0){terminal(id);return;}
    if(kind==2){std::copy(value(plan->children[n[3]])+tile.begin,
        value(plan->children[n[3]])+tile.end,out+tile.begin);return;}
    auto tab=plan->table[id];auto sigma=tab->sigma();
    for(int i=tile.begin;i<tile.end;++i) {
      double expected=0.;int64_t start=int64_t(i)*A;
      for(int a=0;a<A;++a)expected+=value(plan->children[n[3]+a])[i]*(actor==player?sigma[start+a]:1.);
      if(!std::isfinite(expected))throw Nonfinite();
      out[i]=expected;
      if(actor==player)for(int a=0;a<A;++a) {
        int64_t j=start+a;double delta=value(plan->children[n[3]+a])[i]-expected;
        double average=own(id)[i]*sigma[j];
        if(!std::isfinite(delta)||!std::isfinite(average))throw Nonfinite();
        if(street==2) {
          // Reduce in ascending public-card order against one frozen profile.
          // First contribution overwrites stale staging after any cancelled
          // attempt. A table shared across cards is reduced, never updated.
          double divisor=sampled_mode?1.:48.;
          double rd=delta/divisor,sa=average/divisor;
          if(tab->accumulated_epoch==attempts) {
            rd+=tab->staged_regret()[j];sa+=tab->staged_sum()[j];
          }
          if(!std::isfinite(rd)||!std::isfinite(sa))throw Nonfinite();
          tab->staged_regret()[j]=rd;tab->staged_sum()[j]=sa;
        } else {
          // Separate products preserve the reference NumPy ufunc ordering.
          volatile double weighted_average=double(weight)*average;
          double r=std::max(tab->regret()[j]+delta,0.);
          double s=tab->sum()[j]+weighted_average;
          if(!std::isfinite(r)||!std::isfinite(s))throw Nonfinite();
          tab->staged_regret()[j]=r;tab->staged_sum()[j]=s;
        }
      }
    }
  }
  void walk(int seat) {
    player=seat;check();std::copy(root_own.begin(),root_own.end(),own(0));
    std::copy(root_reach.begin()+(1-player)*H,root_reach.begin()+(2-player)*H,opponent(0));chance[0]=1.;
    auto begun=std::chrono::steady_clock::now();
    for(int d=0;d<plan->depths;++d) {
      auto &level=plan->forward[d];
      pool.each(int(level.size()),[&](int j){propagate(level[j]);},plan->forward_work[d]);
    }
    auto backward_start=std::chrono::steady_clock::now();
    forward_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(backward_start-begun).count();
    for(int d=plan->depths-1;d>=0;--d) {
      auto &level=plan->backward[d];
      pool.each(int(level.size()),[&](int j){combine(level[j]);},plan->backward_work[d]);
    }
    if(street==2)for(auto tab:plan->decisions) {
      if(seat==0)tab->profile_epoch=attempts;
      if(tab->actor==seat)tab->accumulated_epoch=attempts;
    }
    ++seat_finished;
    backward_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-backward_start).count();
    check();
  }
  template<bool DCFR> void stage_turn() {
    // Discount the previous bank before adding this sweep's unweighted
    // counterfactual regrets. The first sweep has an empty previous bank.
    const double prior=double(t-1)*std::sqrt(double(t-1));
    const double keep=prior/(prior+1.);
    const double quadratic=double(weight)*double(weight);
    auto started=std::chrono::steady_clock::now();
    pool.each(int(staging_tiles.size()),[&](int index){
      check();auto tile=staging_tiles[index];auto tab=tables[tile.node].get();
      if(tab->accumulated_epoch!=attempts)throw std::runtime_error("incomplete full sweep");
      for(int i=tile.begin;i<tile.end;++i)for(int a=0;a<tab->A;++a) {
        int64_t j=int64_t(i)*tab->A+a;
        double r,s;
        if constexpr(DCFR) {
          const double old=tab->regret()[j];
          r=old*(old>0.?keep:0.5)+tab->staged_regret()[j];
          s=tab->sum()[j]+quadratic*tab->staged_sum()[j];
        } else {
          volatile double rd=double(t)*tab->staged_regret()[j];
          volatile double sa=double(weight)*tab->staged_sum()[j];
          r=tab->regret()[j]+rd;s=tab->sum()[j]+sa;
        }
        if(!std::isfinite(r)||!std::isfinite(s))throw Nonfinite();
        tab->staged_regret()[j]=r;tab->staged_sum()[j]=s;
      }
    });
    staging_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count();
  }
  void stage_sampled_turn() {
    // Only tables belonging to the sampled public board participated. Reuse
    // that plan's coalesced tiles rather than copying or scanning other boards.
    auto started=std::chrono::steady_clock::now();
    pool.each(int(plan->staging.size()),[&](int index){
      check();auto tile=plan->staging[index];auto tab=plan->table[tile.node];
      if(tab->accumulated_epoch!=attempts)throw std::runtime_error("incomplete sampled update");
      for(int i=tile.begin;i<tile.end;++i)for(int a=0;a<tab->A;++a) {
        int64_t j=int64_t(i)*tab->A+a;
        volatile double rd=double(t)*tab->staged_regret()[j];
        volatile double sa=double(weight)*tab->staged_sum()[j];
        double r=tab->regret()[j]+rd,s=tab->sum()[j]+sa;
        if(!std::isfinite(r)||!std::isfinite(s))throw Nonfinite();
        tab->staged_regret()[j]=r;tab->staged_sum()[j]=s;
      }
    });
    staging_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count();
  }
  int run_sampled(const int32_t *cards,int count,double seconds,int64_t *result,
                  int abort_after_seat,int abort_after_card) {
    end=std::chrono::steady_clock::now()+std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(std::max(0.,seconds)));
    result[0]=0;result[1]=-1;
    try {
      if(!sampled_mode||street!=2)throw std::invalid_argument("not sampled turn mode");
      for(int i=0;i<count;++i) {
        check();int card=cards[i];
        if(card<0||card>=52)throw std::invalid_argument("invalid sampled card");
        if(!plans[card]){result[1]=card;return 3;}
        ++attempts;t=rounds+1;weight=t>uint64_t(average_delay)?t-average_delay:0;
        plan=plans[card].get();++card_started;
        walk(0);if(abort_after_seat==0)throw Expired();
        walk(1);if(abort_after_seat==1)throw Expired();++card_finished;
        if(abort_after_card==0)throw Expired();
        stage_sampled_turn();
        if(abort_after_card==48)throw Expired();
        check();
        // All traversal work is joined. There is no throwing operation within
        // this publication: flip only touched table banks, retaining every
        // unvisited board's previous tables and per-table averaging counters.
        auto commit_start=std::chrono::steady_clock::now();
        for(auto tab:plan->decisions) {
          tab->local_bank=1-tab->local_bank;++tab->sweeps;
          if(weight)++tab->average_sweeps;
        }
        ++rounds;++boards[card];++result[0];
        commit_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-commit_start).count();
      }
      return 0;
    }catch(const Expired&){return 1;}catch(const Nonfinite&){return 4;}catch(...){return 2;}
  }
  int run(const int32_t *cards,int card_count,int count,double seconds,int64_t *result,
          int abort_after_seat,int abort_after_card) {
    end=std::chrono::steady_clock::now()+std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(std::max(0.,seconds)));
    result[0]=0;result[1]=-1;
    try {
      if(sampled_mode)throw std::invalid_argument("sampled mode requires sampled run entry point");
      if(card_count!=(street==2?48:1))throw std::invalid_argument("incomplete public enumeration");
      for(int j=0;j<card_count;++j) {
        check();int card=cards[j];
        if(card<0||card>=53||(j>0&&cards[j-1]>=card))throw std::invalid_argument("unordered public enumeration");
        if(!plans[card]){result[1]=card;return 3;}
      }
      for(int i=0;i<count;++i) {
        check();++attempts;t=rounds+1;weight=t>uint64_t(average_delay)?t-average_delay:0;
        for(int j=0;j<card_count;++j) {
          check();plan=plans[cards[j]].get();++card_started;
          walk(0);if(abort_after_seat==0)throw Expired();
          walk(1);if(abort_after_seat==1)throw Expired();++card_finished;
          if(abort_after_card==j)throw Expired();
        }
        if(street==2) {
          if(discounted)stage_turn<true>();
          else stage_turn<false>();
        }
        if(abort_after_card==48)throw Expired(); // Test hook after weighting, before bank publication.
        check();
        // Every table participates in every full-card round (or river solve).
        // One global bank flip publishes both seats and all public cards at
        // once. No learning payload is copied and no failing work follows.
        auto commit_start=std::chrono::steady_clock::now();
        live_bank=1-live_bank;++rounds;++result[0];
        for(int j=0;j<card_count;++j)++boards[cards[j]];
        commit_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-commit_start).count();
      }
      return 0;
    }catch(const Expired&){return 1;}catch(const Nonfinite&){return 4;}catch(...){return 2;}
  }
};
}
extern "C" {
void *hunl_combined_create(int threads,int H,int street,int delay,const double *own,const double *reach) {
  try{return new combined::Engine(threads,H,street,delay,own,reach);}catch(...){return nullptr;}
}
void hunl_combined_destroy(void *handle){delete static_cast<combined::Engine*>(handle);}
void hunl_combined_shutdown(void *handle){static_cast<combined::Engine*>(handle)->pool.shutdown();}
int hunl_combined_set_dcfr(void *handle) {
  auto e=static_cast<combined::Engine*>(handle);
  if(e->street!=2||e->sampled_mode||e->rounds||!e->tables.empty())return 2;
  e->discounted=true;return 0;
}
int hunl_combined_set_sampled(void *handle) {
  auto e=static_cast<combined::Engine*>(handle);
  if(e->street!=2||e->discounted||e->rounds||!e->tables.empty())return 2;
  e->sampled_mode=true;return 0;
}
int hunl_combined_add_table(void *handle,int actions,int actor,const double *d,const double *r,const double *s) {
  try{return static_cast<combined::Engine*>(handle)->add_table(actions,actor,d,r,s);}catch(...){return -1;}
}
void *hunl_combined_table_data(void *handle,int id) {
  return static_cast<combined::Engine*>(handle)->tables.at(id)->data.data();
}
int hunl_combined_add_plan(void *handle,int card,const int64_t *nodes,const int32_t *children,
 const int32_t *cards,const int32_t *groups,const int32_t *ranks,const uint8_t *valid,
 const int32_t *order,const int32_t *starts,const int32_t *ids,int N,int depths) {
  try{static_cast<combined::Engine*>(handle)->add_plan(card,nodes,children,cards,groups,ranks,valid,order,starts,ids,N,depths);return 0;}
  catch(...){return 2;}
}
int hunl_combined_run(void *handle,const int32_t *cards,int card_count,int count,double seconds,int64_t *out,int abort_after_seat,int abort_after_card) {
  return static_cast<combined::Engine*>(handle)->run(cards,card_count,count,seconds,out,abort_after_seat,abort_after_card);
}
int hunl_combined_run_sampled(void *handle,const int32_t *cards,int count,double seconds,int64_t *out,int abort_after_seat,int abort_after_card) {
  return static_cast<combined::Engine*>(handle)->run_sampled(cards,count,seconds,out,abort_after_seat,abort_after_card);
}
void hunl_combined_table_state(void *handle,uint64_t *out,size_t capacity) {
  auto e=static_cast<combined::Engine*>(handle);
  for(size_t i=0;i<std::min(e->tables.size(),capacity);++i) {
    auto tab=e->tables[i].get();out[3*i]=tab->bank();
    out[3*i+1]=e->sampled_mode?tab->sweeps:e->rounds;
    out[3*i+2]=e->sampled_mode?tab->average_sweeps:
      (e->rounds>uint64_t(e->average_delay)?e->rounds-e->average_delay:0);
  }
}
void hunl_combined_stats(void *handle,uint64_t *out,uint64_t *boards,uint64_t *sweeps,size_t sweep_capacity) {
  auto e=static_cast<combined::Engine*>(handle);
  out[0]=e->rounds;out[1]=e->pool.peak.load();out[2]=e->pool.jobs.load();out[3]=e->bytes();
  out[4]=e->table_allocations;out[5]=e->workspace_allocations;out[6]=e->pool.dispatches.load();
  out[7]=e->forward_ns;out[8]=e->backward_ns;out[9]=e->commit_ns;out[10]=e->pool.wait_ns.load();
  out[11]=e->live_bank;out[12]=e->staging_ns;out[13]=e->attempts;
  out[14]=e->card_started;out[15]=e->card_finished;out[16]=e->seat_finished;
  out[17]=e->pool.local_calls.load();
  if(boards)std::copy(e->boards,e->boards+53,boards);
  if(sweeps)for(size_t i=0;i<std::min(e->tables.size(),sweep_capacity);++i){
    sweeps[2*i]=e->sampled_mode?e->tables[i]->sweeps:e->rounds;
    sweeps[2*i+1]=e->sampled_mode?e->tables[i]->average_sweeps:
      (e->rounds>uint64_t(e->average_delay)?e->rounds-e->average_delay:0);
  }
}
}
