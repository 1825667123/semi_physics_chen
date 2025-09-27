import numpy as np
import h5py

def get_train_data(batch_size):
    dataset_path='../data/train/dataset.h5'
    f=h5py.File(dataset_path,'r')
    tot_num=np.array(f["dataset"]['length'])
    index=0
    while True:
        if (index+1)*batch_size>=tot_num:
            x=f["dataset"]['input'][index*batch_size:]
            y=f["dataset"]['label'][index*batch_size:]
            index=0
        else:
            x=f["dataset"]['input'][index*batch_size:(index+1)*batch_size]
            y=f["dataset"]['label'][index*batch_size:(index+1)*batch_size]
            index=index+1

        yield x,[y,y]
    f.close()

def get_dev_data(batch_size):
    dataset_path='../data/dev/dataset.h5'
    f=h5py.File(dataset_path,'r')
    tot_num=np.array(f["dataset"]['length'])
    index=0
    while True:
        if (index+1)*batch_size>=tot_num:
            x=f["dataset"]['input'][index*batch_size:]
            y=f["dataset"]['label'][index*batch_size:]
            index=0
        else:
            x=f["dataset"]['input'][index*batch_size:(index+1)*batch_size]
            y=f["dataset"]['label'][index*batch_size:(index+1)*batch_size]
            index=index+1

        yield x,[y,y]
    f.close()


# def read_test_data(path,height,width):
   
#     x=np.zeros((1,height,width,2))
#     with open(path) as f:
#         for nt in range(width):
#             for nr in range(height):
#                 s_data=f.readline().strip()
#                 s_list=s_data.split()
#                 x[0,nt,nr,0]=float(s_list[0])
#                 x[0,nt,nr,1]=float(s_list[1])
        
#     return x


def read_train_data(batch_size):
    dataset_path='../data/train/dataset.h5'
    f=h5py.File(dataset_path,'r')
    tot_num=np.array(f["dataset"]['length'])
    index=np.random.choice(tot_num,batch_size,replace=False)

    x=f["dataset"]['input'][index]
    y=f["dataset"]['label'][index]

    f.close()
    return x,[y,y]

def read_dev_data(batch_size,e,index,snr):
    dataset_path='../case1_data/dev_%s/dataset.h5'%str(e)
    f=h5py.File(dataset_path,'r')
    tot_num=np.array(f["dataset"]['length'])
    # index=np.random.choice(tot_num,batch_size,replace=False)

    x=f["dataset"]['input'][index]
    x_addnoise=add_noise(x,snr)
    y=f["dataset"]['label'][index]

    f.close()
    return x,x_addnoise,[y,y]

def read_test_data(batch_size):
    dataset_path='./dataset.h5'
    f=h5py.File(dataset_path,'r')
    tot_num=np.array(f["dataset"]['length'])
    index=np.random.choice(tot_num,batch_size,replace=False)

    x=f["dataset"]['input'][[0]]
    y=f["dataset"]['label'][[0]]

    f.close()
    return x,[y,y]

def add_noise(x,snr):
    bs,length=x.shape
    noise=np.random.randn(bs,length)
    complex_noise=noise[:,:length//2]+complex(0.0,1.0)*noise[:,length//2:]
    complex_x=x[:,:length//2]+complex(0.0,1.0)*x[:,length//2:]
    signal_power=np.sum(np.abs(complex_x)**2,axis=1)/(length//2)
    noise_power=signal_power/(10.0**(snr/10.0))
    complex_noise=np.math.sqrt(noise_power/2.0)*complex_noise
    complex_x=complex_x+complex_noise
    x_addnoise=np.concatenate((np.real(complex_x),np.imag(complex_x)),axis=1)
    return x_addnoise