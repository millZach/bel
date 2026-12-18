// Stateless synthetic encoders and IMU. All signals come from the solved body state.
namespace fl {
struct Reading {
 const float *p;
 explicit Reading(const float* b,int i):p(b+i*NF){}
 Vec3 v(int j)const{return Vec3(p[j],p[j+1],p[j+2]);}
 Vec3 pos()const{return v(0);}
 Quat q()const{return Quat(p[4],p[5],p[6],p[3]);}
 Vec3 pointVel(Vec3Arg pt)const{return v(7)+v(10).Cross(pt-v(19));}
};
inline void write3(float*dest,Vec3Arg v){
 dest[0]=v.GetX();dest[1]=v.GetY();dest[2]=v.GetZ();
}
inline void sensors(const float*s,const float*target,const float*neutral,const float*scale,
                    float*o,float*r){
 const Reading hip(s,0),chest(s,1);Vec3 p=hip.pos();
 Vec3 cm=ZERO,cv=ZERO;
 float sum=0.f,gap=0.f,work=0.f,torque=0.f;
 for(int i=0;i<NB;i++){
  Reading z(s,i);
  cm+=mass[i]*z.v(19);cv+=mass[i]*z.v(7);sum+=mass[i];gap=std::max(gap,z.p[22]);
  if(!i)continue;
  Reading parent(s,PA[i]);const Quat inv=parent.q().Conjugated();
  Vec3 speed=inv*(z.v(10)-parent.v(10));
  Vec3 dq=(inv*z.q()).GetEulerAngles();
  for(int a=0;a<AX[i];a++){
   int k=A0[i]+a;
   o[28+k]=(dq[a]-neutral[k])/scale[k];
   o[49+k]=.22f*speed[a];
   o[70+k]=(target[k]-neutral[k])/scale[k];
   float t=z.p[16+a]/spec(i,a).force;torque+=t*t;
   work+=fabs(z.p[16+a]*speed[a]);
  }
 }
 cm/=sum;cv/=sum;
 // Global desired heading is -Y. Exclude absolute lateral and forward position.
 o[3]=3.f*(p.GetZ()-1.05f);
 write3(o+4,hip.q()*Vec3::sAxisZ());
 Vec3 h=hip.q()*(-Vec3::sAxisY());o[7]=h.GetX();o[8]=h.GetY();
 write3(o+9,chest.q()*Vec3::sAxisZ());
 write3(o+12,cv);
 write3(o+15,hip.v(10)*.32f);
 write3(o+18,chest.v(10)*.32f);
 Vec3 f=chest.q()*(-Vec3::sAxisY());
 o[21]=f.GetX();o[22]=f.GetY();
 o[23]=8.f*(cm.GetX()-p.GetX());o[24]=8.f*(cm.GetY()-p.GetY());
 o[25]=chest.p[13];o[26]=hip.p[13];o[27]=cm.GetZ()-1.f;
 for(int k=0;k<2;k++){
  Reading foot(s,4+5*k);const Vec3 footpos=foot.pos(),up=foot.q()*Vec3::sAxisZ(),front=foot.q()*(-Vec3::sAxisY());
  auto x=o+91+18*k;
  x[0]=4.f*(footpos.GetX()-p.GetX());x[1]=3.f*(footpos.GetY()-p.GetY());
  x[2]=std::min(3.f,foot.p[14]*12.f);x[3]=std::min(3.f,foot.p[15]*12.f);x[4]=foot.p[13];
  write3(x+5,up);x[8]=front.GetX();x[9]=front.GetY();
  write3(x+10,foot.v(7)*.5f);
  x[13]=s[(3+5*k)*NF+13];x[14]=s[(6+5*k)*NF+13];
  Reading arm(s,6+5*k);
  Vec3 glove=arm.pos()+arm.q()*Vec3(0,0,-.37f);
  write3(x+15,(glove-p)*1.6f);
  const Vec3 v=foot.q().Conjugated()*Vec3::sAxisZ();
  const float vx=v.GetX()<0?1.f:-1.f;
  Vec3 sole=footpos+foot.q()*Vec3(vx*(W-.017f),v.GetY()>0?TOE+.017f:HEEL-.017f,-ANK+.017f)-Vec3::sAxisZ()*.017f;
  Vec3 contact=foot.pointVel(sole);
  r[8+k]=sqrtf(contact.GetX()*contact.GetX()+contact.GetY()*contact.GetY());
  r[10+k]=std::min(foot.p[14],foot.p[15]);
  r[12+k]=glove.GetZ();
  r[14+k]=contact.GetZ();
 }
 o[127]=0.f;
 write3(r,cm);write3(r+3,cv);
 r[6]=work;r[7]=torque;r[16]=gap;
 r[17]=(chest.pos()+chest.q()*Vec3(0,-.015f,.477f)).GetZ();
 r[18]=s[2*NF+13]+s[7*NF+13];
 r[19]=s[5*NF+13]+s[10*NF+13];
}
}
extern "C" void read_sensors(int n,const float*s,const float*target,const float*neutral,const float*scale,float*o,float*r){
 for(int i=0;i<n;i++)fl::sensors(s+i*fl::NF*fl::NB,target+i*fl::NA,neutral,scale,o+i*128,r+i*20);
}
