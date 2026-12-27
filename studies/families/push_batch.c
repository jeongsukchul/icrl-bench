// MetaWorld Push-v3. The caller owns independent model/data pairs and handles reset.
#include <mujoco/mujoco.h>
#include <math.h>
#include <string.h>
void batch(int n, mjModel** models, mjData** datas, double* delta, const float* action,
           double* stats, const int* ix, int threads){
  const double low[]={-.5,.4,.05}, high[]={.5,1.,.5};
  #pragma omp parallel for num_threads(threads) schedule(static)
  for(int i=0;i<n;i++){
    mjModel* m=models[i]; mjData* d=datas[i]; double* b=stats+29*i;
    for(int j=0;j<3;j++)
      d->mocap_pos[j]=fmin(high[j],fmax(low[j],d->mocap_pos[j]+delta[3*i+j]));
    d->mocap_quat[0]=d->mocap_quat[2]=1.;
    d->mocap_quat[1]=d->mocap_quat[3]=0.;
    d->ctrl[0]=action[4*i+3]; d->ctrl[1]=-d->ctrl[0];
    for(int k=0;k<5;k++)mj_step(m,d);
    mj_rnePostConstraint(m,d); mj_forward(m,d);
    for(int k=0;k<6;k++)memcpy(b+k*3,d->xpos+3*ix[k],3*sizeof(double));
    memcpy(b+18,d->geom_xmat+9*ix[6],9*sizeof(double));
    // Only the pad y coordinates are needed, so store tcp in the other slots.
    for(int k=0;k<3;k++)b[12+2*k]=(d->site_xpos[3*ix[7]+k]+d->site_xpos[3*ix[8]+k])*.5;
    b[27]=d->xpos[3*ix[4]+1]; b[28]=d->xpos[3*ix[5]+1];
  }
}
