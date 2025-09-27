interp=0;
support=importdata('support.inp');
mx=96;
mz=96;
SP=zeros(mx,mz);
m=1;
for k=1:mz
    for i=1:mx
        SP(i,k)=support(m);
        m=m+1;
    end
end

xx = 1:mx;
zz = 1:mz;
figure
pcolor(xx,zz,SP)
if interp==1
    shading interp
end