from tensorflow import keras
import model1 as m1
import model2 as m2
from gendata import *
import matplotlib.pyplot as plt
import numpy as np
import tensorflow.keras.backend as K
import tensorflow as tf
import math

plt.switch_backend('agg')

########## 动态显存 ##########
gpus = tf.config.experimental.list_physical_devices(device_type='GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)
#############################

batch_size=32
tot_trains=[50,100,200,500,1000]
tot_dev=500


for tot_train in tot_trains:
    ########## 模型1训练 ##########
    train_generator=get_train_data(batch_size,tot_train)
    dev_generator=get_dev_data(batch_size,tot_dev)
    model=m1.BANet()
    model.compile(optimizer=keras.optimizers.Adam(lr=1e-3),loss=['mse','mse'],loss_weights=[0.0,1.0])
    model_path1='./model_train_best1_%d.hdf5'%tot_train
    model_path2='./model_dev_best1_%d.hdf5'%tot_train
    model_path3='./model_final1_%d.hdf5'%tot_train
    checkpoint1=keras.callbacks.ModelCheckpoint(model_path1,monitor='loss',verbose=1,save_best_only=True)
    checkpoint2=keras.callbacks.ModelCheckpoint(model_path2,monitor='val_loss',verbose=1,save_best_only=True)
    # checkpoint3=keras.callbacks.ReduceLROnPlateau(monitor='loss',factor=0.5,patience=10,verbose=1,mode='auto')
    history=model.fit_generator(train_generator,steps_per_epoch=math.ceil(tot_train/batch_size),epochs=500,validation_data=dev_generator,validation_steps=math.ceil(tot_dev/batch_size),callbacks=[checkpoint1,checkpoint2])
    model.save(model_path3)

    plt.plot(history.history['loss'],label="train_loss")
    plt.plot(history.history['val_loss'],label="val_loss")
    plt.title('model loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend()

    plt.savefig('./model1_%d.png'%tot_train)

    with open('./loss1_%d.txt'%tot_train,'w') as f:
        for loss in history.history['loss']:
            f.write(str(loss)+'\n')

    with open('./val_loss1_%d.txt'%tot_train,'w') as f:
        for val_loss in history.history['val_loss']:
            f.write(str(val_loss)+'\n')

    keras.backend.clear_session()


    ########## 模型2训练 ##########
    train_generator=get_train_data(batch_size,tot_train)
    dev_generator=get_dev_data(batch_size,tot_dev)
    model=m2.BANet()
    model.compile(optimizer=keras.optimizers.Adam(lr=1e-3),loss=['mse','mse'],loss_weights=[0.0,1.0])
    model_path1='./model_train_best2_%d.hdf5'%tot_train
    model_path2='./model_dev_best2_%d.hdf5'%tot_train
    model_path3='./model_final2_%d.hdf5'%tot_train
    checkpoint1=keras.callbacks.ModelCheckpoint(model_path1,monitor='loss',verbose=1,save_best_only=True)
    checkpoint2=keras.callbacks.ModelCheckpoint(model_path2,monitor='val_loss',verbose=1,save_best_only=True)
    # checkpoint3=keras.callbacks.ReduceLROnPlateau(monitor='loss',factor=0.5,patience=10,verbose=1,mode='auto')
    history=model.fit_generator(train_generator,steps_per_epoch=math.ceil(tot_train/batch_size),epochs=500,validation_data=dev_generator,validation_steps=math.ceil(tot_dev/batch_size),callbacks=[checkpoint1,checkpoint2])
    model.save(model_path3)

    plt.plot(history.history['loss'],label="train_loss")
    plt.plot(history.history['val_loss'],label="val_loss")
    plt.title('model loss')
    plt.ylabel('loss')
    plt.xlabel('epoch')
    plt.legend()

    plt.savefig('./model2_%d.png'%tot_train)

    with open('./loss2_%d.txt'%tot_train,'w') as f:
        for loss in history.history['loss']:
            f.write(str(loss)+'\n')

    with open('./val_loss2_%d.txt'%tot_train,'w') as f:
        for val_loss in history.history['val_loss']:
            f.write(str(val_loss)+'\n')

    keras.backend.clear_session()
