// Reproduce the learned head's regularized, 26-bisection shifted linear solve.
extern "C" __global__ void learned_shift4(
    const double *values, const C *vectors, const C *rhs, double *shift, int count
) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count) return;
    double energy[4], offset[4], total=0;
    for(int i=0;i<4;i++) {
        C b;
        for(int p=0;p<4;p++) b=b+vectors[id*16+p*4+i].bar()*rhs[id*4+p];
        energy[i]=b.x*b.x+b.y*b.y;
        offset[i]=fmax(0.,values[id*4+i]-values[id*4]);
        C c=rhs[id*4+i];
        total+=c.x*c.x+c.y*c.y;
    }
    double lo=0., hi=fmax(sqrt(total),1e-15);
    for(int j=0;j<26;j++) {
        double mid=.5*(lo+hi), sum=0.;
        for(int i=0;i<4;i++) {
            double d=fmax(offset[i]+mid,1e-28);
            sum+=energy[i]/(d*d);
        }
        if(sum>1) lo=mid; else hi=mid;
    }
    shift[id]=hi-values[4*id]+2e-12*(1+values[4*id+3]);
}

// Exact forward rule of the learned implicit layer, with 34 bisections.
extern "C" __global__ void implicit_sphere4(
    const double *values, const C *vectors, const C *rhs, C *output, int count
) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count) return;
    const double *ev=values+4*id;
    const C *u=vectors+16*id;
    const C *r=rhs+4*id;
    C b[4],boundary[4];
    double delta[4],energy[4],rhs_norm=0,missing=1,null_max=0;
    double tol=1e-12*fmax(1.,fmax(fabs(ev[0]),fabs(ev[3])));
    for(int i=0;i<4;i++) {
        for(int j=0;j<4;j++) b[i]=b[i]+u[j*4+i].bar()*r[j];
        rhs_norm+=r[i].x*r[i].x+r[i].y*r[i].y;
        energy[i]=b[i].x*b[i].x+b[i].y*b[i].y;
        delta[i]=fmax(0.,ev[i]-ev[0]);
        if(delta[i]<=tol) null_max=fmax(null_max,sqrt(energy[i]));
        else {
            boundary[i]=b[i]*C(1./delta[i]);
            missing-=boundary[i].x*boundary[i].x+boundary[i].y*boundary[i].y;
        }
    }
    rhs_norm=sqrt(rhs_norm);
    double lo=0.,hi=rhs_norm;
    for(int j=0;j<34;j++) {
        double mid=(hi+lo)*.5, sum=0.;
        for(int i=0;i<4;i++) {
            double off=fmax(delta[i]+mid,1e-120);
            sum+=energy[i]/(off*off);
        }
        if(sum>1.) lo=mid; else hi=mid;
    }
    bool hard=(missing>=0. && null_max<=1e-14*rhs_norm);
    boundary[0]=C(sqrt(fmax(0.,missing)));
    for(int i=0;i<4;i++) b[i]=hard?boundary[i]:b[i]*C(1./fmax(delta[i]+hi,1e-120));
    C x[4];
    double power=0.;
    for(int i=0;i<4;i++) {
        for(int j=0;j<4;j++) x[i]=x[i]+u[i*4+j]*b[j];
        power+=x[i].x*x[i].x+x[i].y*x[i].y;
    }
    double inv=1./fmax(sqrt(power),1e-100);
    for(int i=0;i<4;i++) output[4*id+i]=x[i]*C(inv);
}
