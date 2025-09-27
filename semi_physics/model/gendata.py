import numpy as np
import h5py

def get_train_data(batch_size,tot_train):
    dataset_path='../data/train/dataset.h5'
    f=h5py.File(dataset_path,'r')
    # tot_num=np.array(f["dataset"]['length'])
    index=0
    while True:
        if (index+1)*batch_size>=tot_train:
            x=f["dataset"]['input'][index*batch_size:tot_train]
            y=f["dataset"]['label'][index*batch_size:tot_train]
            index=0
        else:
            x=f["dataset"]['input'][index*batch_size:(index+1)*batch_size]
            y=f["dataset"]['label'][index*batch_size:(index+1)*batch_size]
            index=index+1

        yield x,[y,y]
    f.close()

def get_dev_data(batch_size,tot_dev):
    dataset_path='../data/dev/dataset.h5'
    f=h5py.File(dataset_path,'r')
    # tot_num=np.array(f["dataset"]['length'])
    index=0
    while True:
        if (index+1)*batch_size>=tot_dev:
            x=f["dataset"]['input'][index*batch_size:tot_dev]
            y=f["dataset"]['label'][index*batch_size:tot_dev]
            index=0
        else:
            x=f["dataset"]['input'][index*batch_size:(index+1)*batch_size]
            y=f["dataset"]['label'][index*batch_size:(index+1)*batch_size]
            index=index+1

        yield x,[y,y]
    f.close()


def read_test_data(path,height,width):
   
    x=np.zeros((1,height,width,2))
    with open(path) as f:
        for nt in range(width):
            for nr in range(height):
                s_data=f.readline().strip()
                s_list=s_data.split()
                x[0,nt,nr,0]=float(s_list[0])
                x[0,nt,nr,1]=float(s_list[1])
        
    return x


def read_train_data(batch_size):
    dataset_path='../data/train/dataset.h5'
    f=h5py.File(dataset_path,'r')
    tot_num=np.array(f["dataset"]['length'])
    index=np.random.choice(tot_num,batch_size,replace=False)

    x=f["dataset"]['input'][index]
    y=f["dataset"]['label'][index]

    f.close()
    return x,[y,y]

def read_dev_data(batch_size):
    dataset_path='../data/dev/dataset.h5'
    f=h5py.File(dataset_path,'r')
    tot_num=np.array(f["dataset"]['length'])
    index=np.random.choice(tot_num,batch_size,replace=False)

    x=f["dataset"]['input'][index]
    y=f["dataset"]['label'][index]

    f.close()
    return x,[y,y]
