// First Light. SI units, Z up, -Y forward, +X to the robot's left.
// No animation or kinematic targets on the base. Motor commands are relative
// to the parent link. A world is constructed only at the start of an episode.
#include <Jolt/Jolt.h>
#include <Jolt/RegisterTypes.h>
#include <Jolt/Core/Factory.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Core/JobSystemSingleThreaded.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Collision/Shape/BoxShape.h>
#ifdef FL_ARMOR
#include <Jolt/Physics/Collision/Shape/ConvexHullShape.h>
#endif
#include <Jolt/Physics/Collision/Shape/SphereShape.h>
#include <Jolt/Physics/Collision/Shape/CapsuleShape.h>
#include <Jolt/Physics/Collision/Shape/RotatedTranslatedShape.h>
#include <Jolt/Physics/Collision/Shape/StaticCompoundShape.h>
#include <Jolt/Physics/Collision/GroupFilterTable.h>
#include <Jolt/Physics/Body/BodyCreationSettings.h>
#include <Jolt/Physics/Constraints/SixDOFConstraint.h>
#if defined(FL_TRACK)&&defined(FL_LAND)
#include <Jolt/Physics/Body/BodyFilter.h>
#include <Jolt/Physics/Collision/CollideShape.h>
#include <Jolt/Physics/Collision/CollisionCollectorImpl.h>
#include <Jolt/Physics/Collision/NarrowPhaseQuery.h>
#endif
#include <algorithm>
#include <array>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <cstdarg>
#include <memory>
#include <mutex>
#include <vector>
#include <omp.h>
using namespace JPH;
namespace fl {
constexpr int NB=12,NA=21,NF=24;
constexpr int PA[]={-1,0,0,2,3,1,5,0,7,8,1,10};
constexpr int A0[]={-1,0,3,6,7,9,11,12,15,16,18,20};
constexpr int AX[]={0,3,3,1,2,2,1,3,1,2,2,1};
constexpr float DH=.0962f, TH=.4181f, SH=.4736f, ARM=.2627f, ANK=.19240f;
constexpr float W=.0762f, TOE=-.255f, HEEL=.0785f;
constexpr float mass[]={12,32,9,5.1f,3.8f,3.6f,3.1f,9,5.1f,3.8f,3.6f,3.1f};
inline int kind(int i){return i>6?i-5:i;}
inline int mirror(int i){return i>6?1:-1;}
const Vec3 ZERO=Vec3::sZero();
Vec3 joint(int i){
 const float s=mirror(i);
 switch(kind(i)){
 case 1:return Vec3(0,0,.145f);
 case 2:return Vec3(s*DH,0,0);
 case 3:return Vec3(0,0,-TH);
 case 4:return Vec3(0,0,-SH);
 case 5:return Vec3(s*.20905f,0,.25275f);
 case 6:return Vec3(0,0,-ARM);
 default:return ZERO;
 }
}
Quat compose(float pitch,float roll=0.f,float yaw=0.f){
 return Quat::sRotation(Vec3::sAxisZ(),yaw)*Quat::sRotation(Vec3::sAxisY(),roll)*Quat::sRotation(Vec3::sAxisX(),pitch);
}
struct LayerMap final : BroadPhaseLayerInterface {
 uint GetNumBroadPhaseLayers() const override{return 2;}
 BroadPhaseLayer GetBroadPhaseLayer(ObjectLayer l) const override{return BroadPhaseLayer((uint8)l);}
};
struct Pairs final:ObjectLayerPairFilter {bool ShouldCollide(ObjectLayer a,ObjectLayer b)const override{return a||b;}};
struct Layers final:ObjectVsBroadPhaseLayerFilter {bool ShouldCollide(ObjectLayer a,BroadPhaseLayer b)const override{return a||b==BroadPhaseLayer(1);}};
LayerMap mapping;
Pairs pairs;
Layers layers;
struct Actuator {float lo,hi,k,d,force;};
// Limited servos. Torque ratings and inertias are test assumptions.
Actuator spec(int i,int a){
 switch(kind(i)){
 case 1:if (a==0)return {-.48f,1.04f,3800,210,360};
        if (a==1)return {-.4f,.4f,2700,150,260};
        return {-.56f,.56f,1800,110,200};
 case 2:if (a==0)return {-2.4f,.86f,2750,108,315};
        if (a==1)return {-.89f,.89f,2350,95,285};
        return {-.56f,.56f,1250,65,150};
 case 3:return {.0f,2.50f,2550,86,295};
 case 4:if(a==0)return {-.9f,.88f,1800,48,215};
        return {-.53f,.53f,1450,43,135};
 case 5:if(a==0)return {-2.73f,1.35f,720,31,145};
        return i>6?Actuator{-1.58f,.13f,670,29,128}:Actuator{-.13f,1.58f,670,29,128};
 default:return {-2.47f,0.f,565,23,104};
 }
}
using ShapeRef=RefConst<Shape>;
ShapeRef box(Vec3Arg half,float bevel){return new BoxShape(half,bevel);}
ShapeRef offset(Vec3Arg v,QuatArg q,const ShapeRef& shape){return new RotatedTranslatedShape(v,q,shape);}
ShapeRef capsule(float len,float r,float z){return offset(Vec3(0,0,z),compose(.5f*JPH_PI),new CapsuleShape(len/2,r));}
ShapeRef compound(StaticCompoundShapeSettings& ss){
 auto result=ss.Create();if(result.HasError()){fprintf(stderr,"shape: %s\n",result.GetError().c_str());std::abort();}
 return result.Get();
}
#ifdef FL_TRACK
#include "track.hpp"
#endif
#ifdef FL_ARMOR
#include "outer.hpp"
#endif
ShapeRef limb(int i){
 const auto id=Quat::sIdentity();
 switch(kind(i)){
 case 0:return offset(Vec3(0,-.017f,0),id,box(Vec3(.168f,.152f,.112f),.052f));
 case 1:{StaticCompoundShapeSettings ss;
#ifdef FL_ARMOR
  ss.AddShape(ZERO,id,makeThorax());
  ss.AddShape(ZERO,id,makeHead());
#else
  ss.AddShape(Vec3(0,-.018f,.136f),id,box(Vec3(.182f,.168f,.196f),.066f));
  ss.AddShape(Vec3(0,-.015f,.4766f),id,new SphereShape(.137f));
#endif
  ss.AddShape(Vec3(0,0,.34f),compose(.5f*JPH_PI),new CapsuleShape(.065f,.077f));
  return compound(ss);}
 case 2:return capsule(.324f,.092f,-.187f);
 case 3:return capsule(.416f,.086f,-.208f);
 case 4:{StaticCompoundShapeSettings ss;
  ss.AddShape(Vec3(0,.5f*(TOE+HEEL),.058f-ANK),id,box(Vec3(W,.5f*(HEEL-TOE),.058f),.017f));
  ss.AddShape(Vec3(0,-.010f,-.042f),id,box(Vec3(.071f,.09f,.083f),.028f));return compound(ss);}
 case 5:return capsule(.239f,.073f,-.1195f);
 default:{StaticCompoundShapeSettings ss;
  ss.AddShape(Vec3(0,0,-.113f),compose(.5f*JPH_PI),new CapsuleShape(.214f/2,.065f));
  ss.AddShape(Vec3(0,0,-.319f),compose(.5f*JPH_PI),new CapsuleShape(.113f/2,.066f));
  return compound(ss);}
 }
}
struct Config {
 float friction,strength,gravity,tiltx,tilty,heading,height,vx,vy,vz,wx,wy,wz,weight;
};
static_assert(sizeof(Config)==14*sizeof(float));
void trace(const char*fmt,...){
 va_list a;va_start(a,fmt);vfprintf(stderr,fmt,a);va_end(a);fputc('\n',stderr);
}
std::once_flag flag;
void init(){std::call_once(flag,[]{
 RegisterDefaultAllocator(); Trace=trace;
 if(!VerifyJoltVersionID()){fprintf(stderr,"Jolt ABI mismatch\n");std::abort();}
 Factory::sInstance=new Factory();RegisterTypes();
});}
struct Worker {
 TempAllocatorImplWithMallocFallback tmp{768*1024};
 JobSystemSingleThreaded jobs{128};
};
struct Library {
 ShapeRef floor;ShapeRef shape[NB];Ref<GroupFilterTable> mask;
 Library(){
  floor=box(Vec3(300,300,.4f),.02f);mask=new GroupFilterTable(NB);
  for(int i=0;i<NB;i++){
   shape[i]=limb(i);
   if(i)mask->DisableCollision(i,PA[i]);
  }
  // The thigh sockets run under the lower edge of the waist shell.
  mask->DisableCollision(1,2);mask->DisableCollision(1,7);
 }
};
struct World {
 PhysicsSystem physics;
 Body *b[NB]{},*floor=nullptr;
 SixDOFConstraint *motor[NB]{};
 Config cfg;
#if defined(FL_TRACK)&&defined(FL_LAND)
 std::array<float,NS*4> rows{};bool tiled=false;
 struct Only final:BodyFilter{
  BodyID id;explicit Only(BodyID i):id(i){}
  bool ShouldCollide(const BodyID& b)const override{return b==id;}
  bool ShouldCollideLocked(const Body& b)const override{return b.GetID()==id;}
 };
 // The landing build reports support only within 2.5 mm of the floor. On a course the ground
 // is not at zero. Where it is level under the body, measure from that level with the same
 // bound as the flat floor. Across an edge or on a slope, ask the collider for the distance.
 bool planted(const Body*z)const{
  const AABox box=z->GetWorldSpaceBounds();
  const float d0=-box.mMax.GetY(),d1=-box.mMin.GetY();
  float lo=1e9f,hi=-1e9f;
  for(int i=0;i<NS;i++){
   const float*r=rows.data()+i*4;const float a=r[0],b=r[1];
   if(b<=a+.002f||b<d0||a>d1)continue;
   for(float d:{std::max(a,d0),std::min(b,d1)}){
    const float h=r[2]+(r[3]-r[2])*(d-a)/(b-a);lo=std::min(lo,h);hi=std::max(hi,h);
   }
  }
  if(hi<lo)return false;
  if(hi-lo<1e-6f)return !(box.mMin.GetZ()-hi>.0025f);
  CollideShapeSettings s;s.mMaxSeparationDistance=.0025f;
  AnyHitCollisionCollector<CollideShapeCollector> hit;
  physics.GetNarrowPhaseQueryNoLock().CollideShape(z->GetShape(),Vec3::sReplicate(1),z->GetCenterOfMassTransform(),s,RVec3::sZero(),hit,{},{},Only(floor->GetID()));
  return hit.HadHit();
 }
#endif
 using Axis=SixDOFConstraintSettings::EAxis;
 static Axis ax(int i){return Axis(3+i);}
 World(const Library& lib,const Config &c,const float *pose,int vel,int pos,const Shape *terrain=nullptr,const float *profile=nullptr):cfg(c){
#if defined(FL_TRACK)&&defined(FL_LAND)
  if(terrain&&profile){std::copy(profile,profile+NS*4,rows.begin());tiled=true;}
#else
  (void)profile;
#endif
  physics.Init(24,1,128,96,mapping,layers,pairs);
  PhysicsSettings settings;
  settings.mNumVelocitySteps=vel;settings.mNumPositionSteps=pos;
  settings.mPenetrationSlop=.001f;settings.mSpeculativeContactDistance=.0045f;
#ifdef FL_LAND
  // At 4 m/s the shoe can travel 33 mm in a single 120 Hz step.
  // Predict contacts early, then report support only at the actual surface.
  settings.mSpeculativeContactDistance=.046f;
#endif
#ifdef FL_CAST
  settings.mLinearCastThreshold=.12f;
  settings.mLinearCastMaxPenetration=.04f;
#endif
  settings.mMaxInFlightBodyPairs=96;
  settings.mAllowSleeping=false;settings.mBaumgarte=.28f;
  physics.SetPhysicsSettings(settings);physics.SetGravity(Vec3(0,0,-c.gravity));
  auto &bi=physics.GetBodyInterface();
  BodyCreationSettings plane(terrain?terrain:lib.floor.GetPtr(),Vec3(0,0,-.4f),Quat::sIdentity(),EMotionType::Static,0);
  if(terrain)plane.mPosition=ZERO;
  plane.mFriction=c.friction;plane.mRestitution=.0f;
  floor=bi.CreateBody(plane);bi.AddBody(floor->GetID(),EActivation::DontActivate);
  const Quat base=compose(c.tiltx,c.tilty,c.heading);
  Vec3 loc[NB];Quat ori[NB];
  for(int i=0;i<NB;i++){
   if(!i){loc[i]=ZERO;ori[i]=base;}
   else{int p=PA[i];const auto *q=pose+A0[i];
    loc[i]=loc[p]+ori[p]*joint(i);
    ori[i]=ori[p]*compose(q[0],AX[i]>1?q[1]:0,AX[i]>2?q[2]:0);
   }
  }
  float min_z=100;
  for(int i:{4,9}) for(float y:{TOE,HEEL})for(float x:{-W,W})
   min_z=std::min(min_z,(loc[i]+ori[i]*Vec3(x,y,-ANK)).GetZ());
  // Negative height requests an episode-start drop, measured from the
  // lowest transformed bound. This is never called within an episode.
  if(c.height<0){
   for(int i=0;i<NB;i++){
    Vec3 cm=loc[i]+ori[i]*lib.shape[i]->GetCenterOfMass();
    Mat44 m=Mat44::sRotationTranslation(ori[i],cm);
    min_z=std::min(min_z,lib.shape[i]->GetWorldSpaceBounds(m,Vec3::sReplicate(1)).mMin.GetZ());
   }
  }
  Vec3 start(0,0,(c.height>0?c.height:.001f-min_z-c.height));
  const Vec3 vel0(c.vx,c.vy,c.vz),omega(c.wx,c.wy,c.wz);
  for(int i=0;i<NB;i++){
   BodyCreationSettings bd(lib.shape[i],loc[i]+start,ori[i],EMotionType::Dynamic,1);
   bd.mOverrideMassProperties=EOverrideMassProperties::CalculateInertia;
   bd.mMassPropertiesOverride.mMass=mass[i]*c.weight;
   bd.mLinearDamping=.015f;bd.mAngularDamping=.035f;
   bd.mAngularVelocity=omega;
   bd.mLinearVelocity=vel0+omega.Cross(loc[i]+ori[i]*lib.shape[i]->GetCenterOfMass());
   bd.mFriction=(kind(i)==4?1.0f:.68f)*c.friction;
   bd.mRestitution=0;bd.mAllowSleeping=false;bd.mMaxAngularVelocity=33.f;
#ifdef FL_CAST
   if(kind(i)==4)bd.mMotionQuality=EMotionQuality::LinearCast;
#endif
   bd.mCollisionGroup=CollisionGroup(lib.mask,0,i);
   b[i]=bi.CreateBody(bd);bi.AddBody(b[i]->GetID(),EActivation::Activate);
   if(!i)continue;
   SixDOFConstraintSettings j;
   j.mSpace=EConstraintSpace::LocalToBodyCOM;
   j.mPosition1=joint(i)-b[PA[i]]->GetShape()->GetCenterOfMass();
   j.mPosition2=-b[i]->GetShape()->GetCenterOfMass();
   j.mSwingType=ESwingType::Pyramid;
   for(int k=0;k<3;k++){
    j.MakeFixedAxis(Axis(k));
    if(k>=AX[i]){j.MakeFixedAxis(ax(k));continue;}
    Actuator a=spec(i,k);
    j.SetLimitedAxis(ax(k),a.lo,a.hi);
    j.mMotorSettings[ax(k)]=MotorSettings(ESpringMode::StiffnessAndDamping,a.k*c.strength,a.d*sqrtf(c.strength),0.f,a.force*c.strength);
   }
   auto *con=static_cast<SixDOFConstraint*>(j.Create(*b[PA[i]],*b[i]));
   motor[i]=con;
   physics.AddConstraint(con);
   for(int k=0;k<AX[i];k++)con->SetMotorState(ax(k),EMotorState::Position);
  }
  drive(pose);
 }
 void drive(const float *p){
  for(int i=1;i<NB;i++){
   float cmd[3]={};
   for(int k=0;k<AX[i];k++){
    auto a=spec(i,k);cmd[k]=std::clamp(p[A0[i]+k],a.lo,a.hi);
   }
   motor[i]->SetTargetOrientationBS(compose(cmd[0],cmd[1],cmd[2]));
  }
 }
 void off(){
  for(int i=1;i<NB;i++)for(int k=0;k<AX[i];k++)motor[i]->SetMotorState(ax(k),EMotorState::Off);
 }
 void state(float *out,float h)const{
  for(int i=0;i<NB;i++){
   float *p=out+i*NF;
   auto store=[](float*d,Vec3Arg v){d[0]=v.GetX();d[1]=v.GetY();d[2]=v.GetZ();};
   auto *z=b[i];Vec3 pos=z->GetPosition();Quat q=z->GetRotation();
   store(p,pos);p[3]=q.GetW();p[4]=q.GetX();p[5]=q.GetY();p[6]=q.GetZ();
   store(p+7,z->GetLinearVelocity());store(p+10,z->GetAngularVelocity());
   p[13]=physics.WereBodiesInContact(z->GetID(),floor->GetID())?1.f:0.f;
   p[14]=p[15]=0;
   if(kind(i)==4){
    Vec3 v=q.Conjugated()*Vec3::sAxisZ();
    for(int f=0;f<2;f++){
     float y=f?HEEL-.017f:TOE+.017f;
     float x=(v.GetX()<0?1:-1)*(W-.017f);
     float zz=v.GetZ()>0?.017f-ANK:.099f-ANK;
     auto pt=Vec3(x,y,zz);
     p[14+f]=pos.GetZ()+pt.Dot(v)-.017f;
    }
   }
#ifdef FL_LAND
   // A speculative constraint alone does not count as a planted foot.
#ifdef FL_TRACK
   if(tiled){if(p[13]&&!planted(z))p[13]=0.f;}
   else
#endif
   if(z->GetWorldSpaceBounds().mMin.GetZ()>.0025f)p[13]=0.f;
#endif
   store(p+16,h&&i?motor[i]->GetTotalLambdaMotorRotation()/h:ZERO);
   store(p+19,z->GetCenterOfMassPosition());
   p[22]=i?(pos-b[PA[i]]->GetPosition()-b[PA[i]]->GetRotation()*joint(i)).Length():0;
   p[23]=z->GetWorldSpaceBounds().mMin.GetZ();
  }
 }
 int step(Worker& w,const float *p,const float *force,float dt,int ticks,float *out){
  if(p)drive(p);else off();
  if(force&&(force[0]||force[1]||force[2]))b[1]->AddImpulse(Vec3(force[0],force[1],force[2]));
  for(int i=0;i<ticks;i++){
   auto result=physics.Update(dt,1,&w.tmp,&w.jobs);
   if(result!=EPhysicsUpdateError::None)return int(result);
  }
  state(out,dt);return 0;
 }
};
struct Batch {
 Library lib;
 std::vector<ShapeRef> terrains;
 std::vector<float> rows;
 std::vector<std::unique_ptr<World>> world;
 std::vector<std::unique_ptr<Worker>> work;
 int n,threads,vel,pos;
 Batch(int n_,int t,int v,int p):terrains(n_),world(n_),work(t),n(n_),threads(t),vel(v),pos(p){
#ifdef FL_TRACK
  rows.assign(size_t(n_)*NS*4,0.f);
#endif
  for(auto& w:work)w=std::make_unique<Worker>();
 }
};
}
using namespace fl;
extern "C" {
 Batch* create_batch(int n,int t,int v,int p){init();return new Batch(n,t,v,p);}
 void free_batch(Batch*b){delete b;}
#ifdef FL_TRACK
 void assign_terrain(Batch*b,const float*rows,const int*mask){
  #pragma omp parallel for num_threads(b->threads) schedule(static)
  for(int i=0;i<b->n;i++)if(!mask||mask[i]){
   b->terrains[i]=make_track(rows+i*NS*4);
   std::copy(rows+i*NS*4,rows+(i+1)*NS*4,b->rows.begin()+size_t(i)*NS*4);
  }
 }
#endif
#ifdef FL_GRIP
 // The simulator is idle between steps. Only the floor material changes.
 // This cannot reposition, reset or apply an impulse to any body.
 void set_floor_friction(Batch*b,const float*friction){
  for(int i=0;i<b->n;i++)b->world[i]->floor->SetFriction(friction[i]);
 }
#endif
 void reset_batch(Batch*b,const Config*c,const float*start,const int*mask,float*out){
  #pragma omp parallel for num_threads(b->threads) schedule(static)
  for(int i=0;i<b->n;i++)if(!mask||mask[i]){
   const float*profile=nullptr;
#ifdef FL_TRACK
   if(b->terrains[i])profile=b->rows.data()+size_t(i)*NS*4;
#endif
   b->world[i]=std::make_unique<World>(b->lib,c[i],start+i*NA,b->vel,b->pos,b->terrains[i].GetPtr(),profile);
   b->world[i]->state(out+i*NB*NF,0);
  }
 }
 int advance_batch(Batch*b,const float*target,const float*push,float dt,int ticks,float*out){
  int status=0;
  #pragma omp parallel for num_threads(b->threads) schedule(static) reduction(|:status)
  for(int i=0;i<b->n;i++)
   status|=b->world[i]->step(*b->work[omp_get_thread_num()],target?target+i*NA:nullptr,push?push+i*3:nullptr,dt,ticks,out+i*NB*NF);
  return status;
 }
 void actuator_table(float*out){
  for(int i=1;i<NB;i++)for(int k=0;k<AX[i];k++){
   Actuator a=spec(i,k);float*p=out+5*(A0[i]+k);
   p[0]=a.lo;p[1]=a.hi;p[2]=a.k;p[3]=a.d;p[4]=a.force;
  }
 }
}
#include "sense.hpp"
