// A course is a single fixed collider, so every contact still reaches the
// same ground sensor as the flat floor. Positive distance is forward (-Y).
constexpr int NS=32;
ShapeRef make_track(const float *rows){
 StaticCompoundShapeSettings shapes;
 const Vec3 axis=Vec3::sAxisZ();
 for(int i=0;i<NS;i++){
  const float *r=rows+i*4;float a=r[0],b=r[1],y=r[2],z=r[3];
  if(b<=a+.002f)continue;
  const float span=std::hypot(b-a,z-y);
  Quat q=compose(-std::atan2(z-y,b-a));
  const float thickness=.255f;
  const Vec3 pos=Vec3(0,-.5f*(a+b),.5f*(y+z))-q*(axis*thickness);
  ShapeRef slab=box(Vec3(20,.5f*span+.0001f,thickness),.0023f);
  shapes.AddShape(pos,q,slab);
 }
 return compound(shapes);
}
