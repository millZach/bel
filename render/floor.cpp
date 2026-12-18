// Simulated training cameras. The same transforms and ground sensors feed the
// motion picture and these orthographic drawings of the 12 collision bodies.
#include <cairo/cairo.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <cstdio>
#include <cstring>
namespace {
constexpr double PI=3.141592653589793;
struct V {
 double x=0,y=0,z=0;
 V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
 V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
 V operator*(double s)const{return {x*s,y*s,z*s};}
 V cross(V b)const{return {y*b.z-z*b.y,z*b.x-x*b.z,x*b.y-y*b.x};}
};
struct Body {
 const float *p;
 V base()const{return {p[0],p[1],p[2]};}
 V at(double x=0,double y=0,double z=0)const{
  V a={x,y,z},q={p[4],p[5],p[6]},t=q.cross(a)*2.;
  return base()+a+t*p[3]+q.cross(t);
 }
 bool ground()const{return p[13]>.5;}
};
constexpr int mint=0x6DEAD9, amber=0xFFAA70,ivory=0xF3E9D8,ink=0x111518,soft=0x98A7AB;
struct Screen {
 cairo_t*c;
 void rgb(int color,double a=1.){cairo_set_source_rgba(c,((color>>16)&255)/255.,((color>>8)&255)/255.,(color&255)/255.,a);}
 void rect(double x,double y,double w,double h,int color,double a=1.){
  rgb(color,a);cairo_rectangle(c,x,y,w,h);cairo_fill(c);
 }
 void line(V a,V b,double w,int color,double opacity=1.){
  rgb(color,opacity);cairo_set_line_width(c,w);cairo_move_to(c,a.x,a.y);cairo_line_to(c,b.x,b.y);cairo_stroke(c);
 }
 void dot(V a,double radius,int col,double alpha=1.){
  rgb(col,alpha);cairo_arc(c,a.x,a.y,radius,0,2*PI);cairo_fill(c);
 }
 void text(double x,double y,const char*s,double size,int col,bool mono=false,bool bold=false,int align=0){
  cairo_select_font_face(c,mono?"Adwaita Mono":"Adwaita Sans",CAIRO_FONT_SLANT_NORMAL,bold?CAIRO_FONT_WEIGHT_BOLD:CAIRO_FONT_WEIGHT_NORMAL);
  cairo_set_font_size(c,size);rgb(col);cairo_text_extents_t ex;
  if(align){cairo_text_extents(c,s,&ex);x-=(ex.width+ex.x_bearing)*(align*.5);}
  cairo_move_to(c,x,y);cairo_show_text(c,s);
 }
 void oval(V p,double rx,double ry,int col,double a){
  cairo_save(c);cairo_translate(c,p.x,p.y);cairo_scale(c,rx,ry);dot({},1.,col,a);cairo_restore(c);
 }
};
struct Camera:Screen{
 double X,Y,S,az,el,ca,sa,ce,se;V mid;
 const float*z;
 Body body(int i)const{return {z+24*i};}
 V project(V v)const{
  double x=v.x-mid.x,y=v.y-mid.y,u=-sa*x-ca*y;
  return {X+S*(ca*x-sa*y),Y-S*(ce*v.z-se*u),ce*u+se*v.z};
 }
 V pt(int k,double x=0,double y=0,double zz=0)const{return project(body(k).at(x,y,zz));}
 void limb(V a,V b,double wa,double wb,int col,double shade=1.){
  V d=b-a;double f=1./std::max(.01,hypot(d.x,d.y));V t={-d.y*f,d.x*f};
  auto p=a+t*wa,q=b+t*wb,r=b-t*wb,s=a-t*wa;
  rgb(col,shade);cairo_move_to(c,p.x,p.y);cairo_line_to(c,q.x,q.y);cairo_line_to(c,r.x,r.y);cairo_line_to(c,s.x,s.y);cairo_close_path(c);cairo_fill(c);
  dot(a,wa,col,shade);dot(b,wb,col,shade);
 }
 void pin(V p,double r,int col){
  dot(p,r+1.2,0x171D20);dot(p,r,col);dot(p,r*.63,0x292D31);dot(p,r*.26,col);
 }
 void leg(int k,bool near){
  int plate=near?0xEFE0CC:0x818E95,frame=near?0xA39384:0x495760;
  V a=pt(k),b=pt(k+1),c=pt(k+2);
  limb(a,b,.073*S,.048*S,frame);limb(b,c,.057*S,.035*S,frame);
  limb(pt(k,0,-.013,-.065),pt(k,0,-.015,-.29),.082*S,.055*S,plate);
  limb(pt(k+1,0,-.013,-.081),pt(k+1,0,-.004,-.379),.066*S,.042*S,plate);
  line(pt(k+1,0,.019,-.129),pt(k+1,0,.028,-.325),.014*S,frame);
  pin(b,.043*S,plate);
  V toe=pt(k+2,0,-.22,-.143),back=pt(k+2,0,.034,-.143);
  limb(c,pt(k+2,0,-.037,-.123),.051*S,.064*S,frame);
  limb(back,toe,.051*S,.038*S,plate);
  pin(c,.035*S,plate);
  line(pt(k+2,0,-.245,-.181),pt(k+2,0,.064,-.181),.029*S,body(k+2).ground()?mint:frame);
  if(body(k+2).ground())line(pt(k+2,0,-.239,-.177),pt(k+2,0,.055,-.177),.060*S,mint,.20);
 }
 void arm(int k,bool near){
  int plate=near?0xC5B19A:0x65737C,frame=near?0x5C554F:0x3C484F;
  V a=pt(k),b=pt(k+1),d=pt(k+1,0,0,-.28);
  limb(a,b,.061*S,.037*S,frame);limb(b,d,.048*S,.029*S,frame);
  limb(pt(k,0,0,-.049),pt(k,0,0,-.174),.063*S,.044*S,plate);
  limb(pt(k+1,0,0,-.056),pt(k+1,0,0,-.205),.058*S,.039*S,plate);
  pin(b,.035*S,plate);pin(a,.064*S,plate);
  int glove=body(k+1).ground()?amber:plate;
  limb(d,pt(k+1,0,0,-.368),.042*S,.055*S,glove);
 }
 void bodydraw(){
  int back=pt(2).z<pt(7).z?2:7,far=pt(5).z<pt(10).z?5:10;
  leg(back,false);arm(far,false);
  V hip=pt(0),neck=pt(1,0,0,.348),jaw=pt(1,0,-.016,.432),head=pt(1,0,-.016,.499);
  limb(hip,neck,.085*S,.089*S,0x746A60);
  line(hip,neck,.067*S,0xF1CC9E);
  limb(pt(0,0,0,-.025),pt(0,0,-.009,.029),.094*S,.106*S,body(0).ground()?amber:0xB1A08D);
  limb(neck,jaw,.048*S,.058*S,0xA4A5A1);
  limb(pt(1,0,0,.021),pt(1,0,-.008,.234),.091*S,.15*S,body(1).ground()?amber:0xE6D3B8);
  limb(pt(1,0,-.036,.055),pt(1,0,-.043,.218),.079*S,.108*S,0x5B554F);
  line(pt(1,0,-.145,.155),pt(1,0,-.148,.252),.022*S,0xE8B882);
  limb(jaw,head,.089*S,.118*S,ivory);
  V face=pt(1,0,-.075,.487),visor=pt(1,0,-.124,.48);
  limb(face,visor,.081*S,.065*S,0x223036);dot(visor,.042*S,0x137974);dot(visor,.027*S,mint);
  leg(9-back,true);arm(15-far,true);
 }
 void panel(const float *state,double x,double y,double width,double height,int world,int trial,int step,double yaw,bool clean,const float*track,double frameHeight){
  z=state;X=x+.5*width;Y=y+height*.859;S=std::min(height*.389,width*.355);
  if(frameHeight>0.) S=std::min(S,height*.767/frameHeight);
  az=yaw*PI/180.;el=.116;ca=cos(az);sa=sin(az);ce=cos(el);se=sin(el);
  V hip=body(0).base(),head=body(1).at(0,0,.477);mid=hip*.88+head*.12;
  cairo_save(c);cairo_rectangle(c,x,y,width,height);cairo_clip(c);
  auto surface=[&](double y){
   if(track)for(int j=0;j<32;j++){
    const float*g=track+4*j;
    if(-y>=g[0]&&-y<g[1])return g[2]+(g[3]-g[2])*(-y-g[0])/(g[1]-g[0]);
   }
   return 0.;
  };
  if(track){
   // The exact slab ends and top heights used in the Jolt solve.
   Y+=S*surface(mid.y)*ce;
   double xa=mid.x-1.15,xb=mid.x+1.15;
   for(int j=31;j>=0;j--){
    const float*g=track+4*j;
    if(g[1]<=g[0]||g[1]<-mid.y-5||g[0]>-mid.y+5)continue;
    auto polygon=[&](V a,V b,V d,V e,int col){
     rgb(col);cairo_move_to(c,a.x,a.y);
     for(V v:{b,d,e})cairo_line_to(c,v.x,v.y);
     cairo_close_path(c);cairo_fill(c);
    };
    auto v=[&](double x,double d,double h){return project({x,-d,h});};
    V a=v(xa,g[0],g[2]),b=v(xb,g[0],g[2]),d=v(xb,g[1],g[3]),e=v(xa,g[1],g[3]);
    polygon(b,d,v(xb,g[1],-.38),v(xb,g[0],-.38),0x202A31);
    polygon(a,b,d,e,j%2?0x2F3A42:0x34414A);
    if(j&&g[2]>g[-1])polygon(a,b,v(xb,g[0],g[-1]),v(xa,g[0],g[-1]),0x4B5660);
    line(a,b,1.2,j&&fabs(g[2]-g[-1])>.003?0xDDA870:0x657079,.9);
    line(b,d,1.3,0x84939A);line(e,d,.9,0x74868E);
    line(v(mid.x,g[0],g[2]),v(mid.x,g[1],g[3]),1.,0x566773);
   }
  }else{
  for(int t=-8;t<=8;++t){
   double base=.5*round(mid.y*2)+.5*t;
   line(project({mid.x-1.1,base,0}),project({mid.x+1.1,base,0}),.84,0x63717B,.3);
  }
  for(int i=-2;i<=2;++i){
   double ax=.5*round(mid.x*2)+.5*i;
   line(project({ax,mid.y-3.,0}),project({ax,mid.y+3.,0}),.84,0x78838B,i?.22:.43);
  }
  }
  for(int k:{0,1,2,4,7,9,6,11}){
   V r=body(k).base();V p=project({r.x,r.y,surface(r.y)});
   double rad=(k==0||k==1?.29:.17)+r.z*.15;
   oval(p,rad*S,rad*S*.15,0x000000,std::min(.52,.16/std::max(.26,r.z)));
  }
  bodydraw();
  if(!clean){
   char s[72];snprintf(s,sizeof(s),"WORLD %03d",world);
   text(x+16,y+24,s,12.3,step<6?mint:soft,true);
   snprintf(s,sizeof(s),"TRY %04d",trial);text(x+width-16,y+24,s,12.3,step<6?mint:soft,true,false,2);
   if(step<=4)rect(x,y,width,2,mint,.72);
   if(body(1).ground()||body(0).ground()){dot({x+19,y+height-16},3,amber);text(x+30,y+height-12,"DOWN",11,amber,true);}
   else if(hip.z>.93&&head.z>1.47&&(body(4).ground()||body(9).ground())){dot({x+19,y+height-16},3,mint);text(x+30,y+height-12,"UP",11,mint,true);}
  }
  cairo_restore(c);
 }
};
}
extern "C" int board(unsigned char*dst,int width,int height,const float*states,const int*lanes,const int*trials,const int*steps,
 const char*title,const char*label,int iteration,int total,int complete,int overall,int frame,int panels,double yaw,int clean,const float*track,double frameHeight){
 if(width%2||height%2)return -1;
 cairo_surface_t*surf=cairo_image_surface_create_for_data(dst,CAIRO_FORMAT_RGB24,width,height,width*4);
 cairo_t*c=cairo_create(surf);cairo_scale(c,width/1280.,height/720.);
 cairo_set_line_cap(c,CAIRO_LINE_CAP_ROUND);cairo_set_line_join(c,CAIRO_LINE_JOIN_ROUND);
 Camera a;a.c=c;a.rect(0,0,1280,720,ink);char s[180];
 int cols=panels==6?3:(panels==1?1:2),rows=panels/cols;
 double start=clean?0.:73.,h=(clean?720.:598.)/rows,w=1280./cols;
 for(int j=0;j<panels;j++){
  double x=w*(j%cols),y=start+h*(j/cols);
  a.rect(x,y,w,h,0x1B2227);
  a.panel(states+j*12*24,x,y,w,h,lanes[j]+1,trials[j],steps[j],yaw,clean,track?track+j*128:nullptr,frameHeight);
  if(j%cols)a.rect(round(x),y,1,h,0x394247);
  if(j>=cols)a.rect(x,round(y),w,1,0x394247);
 }
 if(!clean){
  a.text(21,31,"FIRST LIGHT   /   BEL",13.5,mint,true,true);
  a.text(20,56,title,22.,ivory,false,true);
  a.text(380,45,label,15.,0xC2CCCA,false);
  snprintf(s,sizeof(s),"%d",complete);
  a.text(1006,32,s,21.,ivory,true,true,2);
  a.text(1006,53,"PRIOR TRIALS",11.5,soft,true,false,2);
  snprintf(s,sizeof(s),"%d / %d",iteration,total);
  a.text(1258,32,s,21.,ivory,true,true,2);
  a.text(1258,53,"TRAINING UPDATE",11.5,soft,true,false,2);
  a.rect(0,671,1280,1,0x384146);
  a.rect(0,671,1280.*iteration/total,2,mint);
  a.dot({24,696},4,mint);a.text(36,701,"Boot contact",14.,0xBCC7C7);
  a.dot({177,696},4,amber);a.text(189,701,"Hand, arm or body contact",14.,0xBCC7C7);
  snprintf(s,sizeof(s),"%d OF %d WORLDS     /     30 HZ",panels,overall);
  a.text(641,701,s,13.,soft,true,false,1);
  int sec=frame/30;
  snprintf(s,sizeof(s),"%02d:%02d:%02d.%02d",sec/3600,sec/60%60,sec%60,frame%30);
  a.text(1258,701,s,14.,ivory,true,false,2);
 }
 cairo_surface_flush(surf);int e=cairo_status(c);cairo_destroy(c);cairo_surface_destroy(surf);return e;
}
