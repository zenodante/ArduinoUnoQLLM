#include "lfm3/forward.hpp"
#include <cstdio>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <algorithm>
using namespace lfm3;
int main(int argc, char** argv){
 if(argc!=2) return 2;
 ModelView mv; mv.open(argv[1]); Tokenizer tok;tok.init(mv);
 EngineOptions opt;opt.keep_full_logits=true;
 Engine eng;eng.init(mv,opt);
 // Test-only: change the active width between calls. Scratch uses kMaxBatch.
 auto &opts=const_cast<EngineOptions &>(eng.options());
 Session s;s.init(mv,SessionConfig{});SamplingParams sp;
 std::string sample;
 for(int k=0;k<15;++k)sample+="请根据以下技术文档，用中文解释嵌入式人工智能与边缘计算如何结合。 The LFM3 model uses grouped query attention and gated convolutions.\n";
 auto ids=tok.encode(sample,false);
 if(ids.size()<168) return 2;
 printf("p,b,rep,id,ms,ffn,conv,proj,other,head,logit_diff\n");
 std::map<int,std::vector<float>> previous;
 auto run=[&](int p,int b,int rep) {
     opts.chunk_size=b;s.reset();
     StepTiming t{};
     int id=eng.prefill(s,std::vector<int32_t>(ids.begin(),ids.begin()+p),sp,true,&t);
     if(rep<0)return;
     if(!previous.count(p)) previous[p]=s.logits;
     size_t count=0; for(int i=0;i<128000;++i)count+=previous[p][i]!=s.logits[i];
     printf("%d,%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%zu\n",p,b,rep,id,t.total_ms,t.ffn_ms,t.conv_proj_ms,t.attn_proj_ms,t.other_ms,t.lm_head_ms,count);fflush(stdout);
 };
 run(24,8,-1);
 for (int p:{39,168,33})for(int r=0;r<3;++r)for(int ix=0;ix<3;++ix){ int bs[]={8,12,16};run(p,bs[(ix+r)%3],r);}
}
