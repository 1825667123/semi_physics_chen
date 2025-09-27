import numpy as np

data=np.zeros((14112,7))
with open('./e_new.txt','r') as f:
    for i in range(14112):
        line=f.readline()
        l=line.split()
        for (index,j) in enumerate(l):
            data[i,index]=str(j)

data_new=data[data[:,2]==5]
with open('./e_new_5g.txt','w') as f:
    for i in range(data_new.shape[0]):
        for j in range(data_new.shape[1]):
            f.write(str(data_new[i,j])+' ')
        f.write('\n')

index=data_new[:,1]
with open('./index.inp','w') as f:
    for i in range(index.shape[0]):
       f.write(str(index[i])+'\n')
    f.write('\n')

nt=36
nr=72
valid_nr=49

with open('./tloc.inp','w') as f:
    f.write('total num\n')
    f.write('%d\n'%nt)
    f.write('Transmitter locations(x,z):\n')
    for i in range(nt):
        theta=i*(np.pi/180)*(360/nt)
        rho=0.72
        x=rho*np.cos(theta)
        z=rho*np.sin(theta)
        f.write(str(x)+' '+str(z)+'\n')

with open('./rloc.inp','w') as f:
    f.write('valid num\n')
    f.write('%d\n'%valid_nr)
    f.write('total num\n')
    f.write('%d\n'%nr)
    f.write('Receiver locations(x,z):\n')
    for i in range(nr):
        theta=i*(np.pi/180)*(360/nr)
        rho=0.76
        x=rho*np.cos(theta)
        z=rho*np.sin(theta)
        f.write(str(x)+' '+str(z)+'\n')