data_1g=importdata('./e_new_3g.txt');

artifact_Ezsct_data=importdata('./Esctz_fre1.dat');
artifact_Ezinc_data=importdata('./Einc_recv_fre1.dat');

artifact_Ezsct=artifact_Ezsct_data(:,1)+1i*artifact_Ezsct_data(:,2);
artifact_Ezinc=artifact_Ezinc_data(:,1)+1i*artifact_Ezinc_data(:,2);
artifact_Eztot=artifact_Ezsct+artifact_Ezinc;

artifact_Ezinc_reshape=reshape(artifact_Ezinc,49,36).';

experiment_Eztot=data_1g(:,4)+1i*data_1g(:,5);
experiment_Ezinc=data_1g(:,6)+1i*data_1g(:,7);
experiment_Ezsct=experiment_Eztot-experiment_Ezinc;

experiment_Ezinc_reshape=reshape(experiment_Ezinc,49,36).';

artifact_Ezinc_opposite=artifact_Ezinc_reshape(:,25);
experiment_Ezinc_opposite=experiment_Ezinc_reshape(:,25);

coef_opposite=artifact_Ezinc_opposite./experiment_Ezinc_opposite;

coef=artifact_Ezinc./experiment_Ezinc;

Ezsct=coef.*experiment_Ezsct;

Ezinc=coef.*experiment_Ezinc;

Ezsct_opposie=zeros(36*49,1);
for m=1:36
    Ezsct_opposie(1+(m-1)*49:m*49)=coef_opposite(m)*experiment_Ezsct(1+(m-1)*49:m*49);
end

Ezinc_opposie=zeros(36*49,1);
for m=1:36
    Ezinc_opposie(1+(m-1)*49:m*49)=coef_opposite(m)*experiment_Ezinc(1+(m-1)*49:m*49);
end

Ezsct_opposie_apart=[real(Ezsct_opposie),imag(Ezsct_opposie)];

% save Esct.inp -ascii Ezsct_opposie_apart

figure
plot(real(artifact_Ezsct),'r');
hold on;
plot(real(Ezsct_opposie),'b');
title('Real');
legend('模拟','实测');

figure
plot(imag(artifact_Ezsct),'r');
hold on;
plot(imag(Ezsct_opposie),'b');
title('Imag');
legend('模拟','实测');

norm(artifact_Ezsct-Ezsct_opposie)/norm(artifact_Ezsct)
