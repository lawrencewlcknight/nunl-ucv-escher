// Resident full-range learning. Public trees and information-set tables survive
// round boundaries; only complete pairs of seat updates are committed.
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

namespace throughput {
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
  int remaining = 0, count = 0;
  std::atomic<int> next{0};
  std::function<void(int)> work;
  std::exception_ptr error;
  void execute() {
    try {
      for(int i=next.fetch_add(1);i<count;i=next.fetch_add(1)) {
        auto current=active.fetch_add(1)+1, maximum=peak.load();
        while(maximum<current && !peak.compare_exchange_weak(maximum,current)) {}
        try {work(i);} catch(...) {active.fetch_sub(1);throw;}
        jobs.fetch_add(1);active.fetch_sub(1);
      }
    } catch(...) {
      next.store(count);
      std::lock_guard<std::mutex> lock(mutex);
      if(!error) error=std::current_exception();
    }
  }
public:
  int size;
  std::atomic<uint64_t> active{0}, peak{0}, jobs{0}, dispatches{0}, wait_ns{0};
  explicit Pool(int n):size(n) {
    if(n<1 || n>16) throw std::invalid_argument("threads outside 1..16");
    try {
      for(int i=1;i<n;++i) workers.emplace_back([this]{
        uint64_t seen=0;
        for(;;) {
          {std::unique_lock<std::mutex> lock(mutex);
            ready.wait(lock,[&]{return stopping || generation!=seen;});
            if(stopping) return;
            seen=generation;}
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
  template<class F> void each(int n,F f) {
    if(!n)return;
    // Tiny work stays local; wide levels are coalesced into reusable tiles.
    if(size==1 || n==1) {
      peak.store(std::max<uint64_t>(1,peak.load()));
      for(int i=0;i<n;++i){f(i);jobs.fetch_add(1);}return;
    }
    {std::lock_guard<std::mutex> lock(mutex);
      count=n;next.store(0);error=nullptr;work=f;
      remaining=size-1;++generation;dispatches.fetch_add(1);}
    ready.notify_all();execute();
    auto waiting=std::chrono::steady_clock::now();
    std::unique_lock<std::mutex> lock(mutex);
    done.wait(lock,[&]{return remaining==0;});
    wait_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-waiting).count());
    // All submitted tasks have finished, including after any cancellation.
    work=nullptr;
    if(error)std::rethrow_exception(error);
  }
};

struct Table {
  int H,A,actor;
  int64_t size;
  Vec data; // default, regret, average sum, profile, staged regret, staged sum
  uint64_t sweeps=0,average_sweeps=0;
  Table(int h,int a,int p,const double *d,const double *r,const double *s):
    H(h),A(a),actor(p),size(int64_t(h)*a),data(6*size,0.) {
    std::copy(d,d+size,def());std::copy(r,r+size,regret());std::copy(s,s+size,sum());
  }
  double *def(){return data.data();}
  double *regret(){return data.data()+size;}
  double *sum(){return data.data()+2*size;}
  double *sigma(){return data.data()+3*size;}
  double *staged_regret(){return data.data()+4*size;}
  double *staged_sum(){return data.data()+5*size;}
  void match(int begin,int end,bool provisional) {
    auto r=provisional?staged_regret():regret();auto p=sigma();
    for(int i=begin;i<end;++i) {
      int64_t j=int64_t(i)*A;double mass=0.;
      for(int a=0;a<A;++a)mass+=std::max(r[j+a],0.);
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
  std::vector<std::vector<Tile>> forward,backward;
  uint64_t bytes()const {
    uint64_t n=sizeof(*this)+table.capacity()*sizeof(Table*)+decisions.capacity()*sizeof(Table*);
    n+=(forward.capacity()+backward.capacity())*sizeof(std::vector<Tile>);
    for(auto &v:forward)n+=v.capacity()*sizeof(Tile);
    for(auto &v:backward)n+=v.capacity()*sizeof(Tile);
    return n;
  }
};
struct Engine {
  Pool pool;
  int H,street,average_delay;
  Vec root_own,root_reach,workspace,chance;
  std::vector<std::unique_ptr<Table>> tables;
  std::unique_ptr<Plan> plans[53];
  uint64_t rounds=0,boards[53]={0},table_allocations=0,workspace_allocations=0;
  uint64_t forward_ns=0,backward_ns=0,commit_ns=0;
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
    n+=tables.capacity()*sizeof(std::unique_ptr<Table>);
    for(auto &a:tables)n+=sizeof(Table)+a->data.capacity()*8;
    for(auto &p:plans)if(p)n+=p->bytes();
    return n;
  }
  int add_table(int A,int actor,const double *d,const double *r,const double *s) {
    tables.emplace_back(std::make_unique<Table>(H,A,actor,d,r,s));++table_allocations;
    return int(tables.size())-1;
  }
  void add_plan(int card,const int64_t *nodes,const int32_t *children,const int32_t *cards,
      const int32_t *groups,const int32_t *ranks,const uint8_t *valid,
      const int32_t *order,const int32_t *starts,const int32_t *ids,int N,int depths) {
    if(card<0||card>=53||plans[card])throw std::invalid_argument("invalid plan");
    auto p=std::make_unique<Plan>();
    p->nodes=nodes;p->children=children;p->cards=cards;p->groups=groups;p->ranks=ranks;
    p->valid=valid;p->N=N;p->H=H;p->depths=depths;p->table.resize(N,nullptr);
    p->forward.resize(depths);p->backward.resize(depths);
    for(int i=0;i<N;++i)if(nodes[8*i]==1) {
      if(ids[i]<0 || size_t(ids[i])>=tables.size())throw std::invalid_argument("unknown table");
      p->table[i]=tables[ids[i]].get();p->decisions.push_back(p->table[i]);
    }
    for(int d=0;d<depths;++d) {
      int count=starts[d+1]-starts[d];
      // Narrow levels split hands, broad levels coalesce all hands per node.
      int tile=(pool.size>1 && count<pool.size*2)?256:H;
      for(int j=starts[d];j<starts[d+1];++j) {
        int id=order[j];bool terminal=nodes[8*id]==0;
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
    if(kind==1 && (player==0 || (street==3 && actor==0)))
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
        // NumPy control performs multiply and add in separate ufuncs.
        // Volatile products prevent FMA contraction changing near-zero regret
        // signs, which can otherwise amplify into a different future policy.
        volatile double weighted_delta=double(t)*delta;
        volatile double weighted_average=double(weight)*average;
        double r=street==3?std::max(tab->regret()[j]+delta,0.):tab->regret()[j]+weighted_delta;
        double s=tab->sum()[j]+weighted_average;
        if(!std::isfinite(delta)||!std::isfinite(average)||!std::isfinite(r)||!std::isfinite(s))throw Nonfinite();
        tab->staged_regret()[j]=r;tab->staged_sum()[j]=s;
      }
    }
  }
  void walk(int seat) {
    player=seat;check();std::copy(root_own.begin(),root_own.end(),own(0));
    std::copy(root_reach.begin()+(1-player)*H,root_reach.begin()+(2-player)*H,opponent(0));chance[0]=1.;
    auto begun=std::chrono::steady_clock::now();
    for(auto &level:plan->forward)pool.each(int(level.size()),[&](int j){propagate(level[j]);});
    auto backward_start=std::chrono::steady_clock::now();
    forward_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(backward_start-begun).count();
    for(auto it=plan->backward.rbegin();it!=plan->backward.rend();++it) {
      auto &level=*it;pool.each(int(level.size()),[&](int j){combine(level[j]);});
    }
    backward_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-backward_start).count();
    check();
  }
  int run(const int32_t *cards,int count,double seconds,int64_t *result,int abort_after_seat) {
    end=std::chrono::steady_clock::now()+std::chrono::duration_cast<std::chrono::steady_clock::duration>(
      std::chrono::duration<double>(std::max(0.,seconds)));
    result[0]=0;result[1]=-1;
    try {
      for(int i=0;i<count;++i) {
        check();int card=cards[i];if(card<0||card>=53)throw std::invalid_argument("invalid card");
        if(!plans[card]){result[1]=card;return 3;}
        plan=plans[card].get();t=rounds+1;weight=t>uint64_t(average_delay)?t-average_delay:0;
        walk(0);if(abort_after_seat==0)throw Expired();
        walk(1);if(abort_after_seat==1)throw Expired();check();
        // No potentially failing operation or deadline check within the commit.
        // Tasks are already joined; live regrets/sums stay at the prior complete
        // profile until the entire pair has passed the checks above.
        auto commit_start=std::chrono::steady_clock::now();
        for(auto tab:plan->decisions) {
          std::memcpy(tab->regret(),tab->staged_regret(),tab->size*sizeof(double));
          std::memcpy(tab->sum(),tab->staged_sum(),tab->size*sizeof(double));
          ++tab->sweeps;if(weight)++tab->average_sweeps;
        }
        commit_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-commit_start).count();
        ++rounds;++boards[card];++result[0];
      }
      return 0;
    }catch(const Expired&){return 1;}catch(const Nonfinite&){return 4;}catch(...){return 2;}
  }
};
}
extern "C" {
void *hunl_throughput_create(int threads,int H,int street,int delay,const double *own,const double *reach) {
  try{return new throughput::Engine(threads,H,street,delay,own,reach);}catch(...){return nullptr;}
}
void hunl_throughput_destroy(void *handle){delete static_cast<throughput::Engine*>(handle);}
void hunl_throughput_shutdown(void *handle){static_cast<throughput::Engine*>(handle)->pool.shutdown();}
int hunl_throughput_add_table(void *handle,int actions,int actor,const double *d,const double *r,const double *s) {
  try{return static_cast<throughput::Engine*>(handle)->add_table(actions,actor,d,r,s);}catch(...){return -1;}
}
void *hunl_throughput_table_data(void *handle,int id) {
  return static_cast<throughput::Engine*>(handle)->tables.at(id)->data.data();
}
int hunl_throughput_add_plan(void *handle,int card,const int64_t *nodes,const int32_t *children,
 const int32_t *cards,const int32_t *groups,const int32_t *ranks,const uint8_t *valid,
 const int32_t *order,const int32_t *starts,const int32_t *ids,int N,int depths) {
  try{static_cast<throughput::Engine*>(handle)->add_plan(card,nodes,children,cards,groups,ranks,valid,order,starts,ids,N,depths);return 0;}
  catch(...){return 2;}
}
int hunl_throughput_run(void *handle,const int32_t *cards,int count,double seconds,int64_t *out,int abort_after_seat) {
  return static_cast<throughput::Engine*>(handle)->run(cards,count,seconds,out,abort_after_seat);
}
void hunl_throughput_stats(void *handle,uint64_t *out,uint64_t *boards,uint64_t *sweeps) {
  auto e=static_cast<throughput::Engine*>(handle);
  out[0]=e->rounds;out[1]=e->pool.peak.load();out[2]=e->pool.jobs.load();out[3]=e->bytes();
  out[4]=e->table_allocations;out[5]=e->workspace_allocations;out[6]=e->pool.dispatches.load();
  out[7]=e->forward_ns;out[8]=e->backward_ns;out[9]=e->commit_ns;out[10]=e->pool.wait_ns.load();
  if(boards)std::copy(e->boards,e->boards+53,boards);
  if(sweeps)for(size_t i=0;i<e->tables.size();++i){sweeps[2*i]=e->tables[i]->sweeps;sweeps[2*i+1]=e->tables[i]->average_sweeps;}
}
}
