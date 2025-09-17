[Data,Head]=xlsread('C:\Users\86158\Desktop\数据.xlsx');
for i=1:length(Data) 
    Datenum(i,1)=datenum(Head{i+1,1});
end
t = datetime(Datenum,'ConvertFrom','datenum');
t_weekend=isweekend(t);
m=length(Data);
for i=1:m
    if t_weekend(m+1-i,1)==1
    t(m+1-i,:)=[];
    Data(m+1-i,:)=[];
    else    
    end
end
DataAll=[datenum(t),Data];
DataClear= DataAll(all(~isnan(DataAll),2),:);
tFinal=datetime(DataClear(:,1),'ConvertFrom','datenum');
Rate=100.*tick2ret(DataClear(:,2:end));
h=[];
for i=1:size(Rate,2)
    h(1,i)= adftest(Rate(:,i));
end
[m,n]=size(Rate);
for i=1:5
    VAR=varm(n,i);
    VAR.Constant=zeros(n,1);
    [EstMdl,EstParamCov,LogL]= estimate(VAR,Rate);
    numParams = i*n^2;
    [~,bic(i,1)]= aicbic(LogL,numParams,m);
end
[p,q]= find(min(bic)==bic);
VAR=varm(n,1);
[EstMdl,EstParamCov,LogL]= estimate(VAR,Rate);
[~,Root]=eig(EstMdl.AR{1,1});
for i=1:length(Root)
    if (real(Root(i,i)))^2+(imag(Root(i,i)))^2<=1
        RootTest(i,1)=1;
    else
         RootTest(i,1)=0;
    end
end
[EstMdl,EstParamCov,LogL]= estimate(VAR,Rate);
gFEVD = fevd(EstMdl, 'Method', 'generalized', 'NumObs', 5);gFEVD5=[];
for i=1:n
    for j=1:n
        gFEVD5(j,i)=gFEVD(5,i,j); 
    end
end
NgFEVD5=[];
for i=1:n
    NgFEVD5(i,:)=gFEVD5(i,:)/sum(gFEVD5(i,:));
end
FromTo=[];FEVD5Total_Sum=[];
for j=1:n
    FromTo(j,1)=sum(NgFEVD5(:,j))-NgFEVD5(j,j);
    FromTo(j,2)=sum(NgFEVD5(j,:))-NgFEVD5(j,j);
    FromTo(j,3)=FromTo(j,1)-FromTo(j,2);
end
FEVD5Total_Sum=(sum(sum(NgFEVD5))-trace(NgFEVD5))/3;
RateGroup={};
for i=1:(length(Rate)-199)
    RateNormal=Rate(i:i+199,:);
    RateGroup{i,1}=RateNormal;
end
m=size(RateGroup,1);
ARCell={};
CovarianceCell={};
for i=1:m
    VAR=varm(n,1);
    VAR.Constant=zeros(n,1);
    [EstMdl,EstParamCov,LogL]= estimate(VAR,RateGroup{i,1});
    ARCell{i,1}=EstMdl.AR;
    CovarianceCell{i,1}=EstMdl.Covariance;
end
NgFEVD5Cell={};NgFEVD5_Sum=[];
for k=1:m   
    EstMdl.Constant=zeros(n,1);
    EstMdl.AR=ARCell{k,1};
    EstMdl.Covariance=CovarianceCell{k,1};
    gFEVD = fevd(EstMdl, 'Method', 'generalized', 'NumObs', 5);
    for i=1:n
        for j=1:n
            gFEVD5(j,i)=gFEVD(5,i,j); 
        end
    end
    NgFEVD5=[];
    for i=1:n
        NgFEVD5(i,:)=100*gFEVD5(i,:)/sum(gFEVD5(i,:));
    end
    NgFEVD5_Sum(k,:)=(sum(sum(NgFEVD5))-trace(NgFEVD5))/3;
    NgFEVD5Cell{k,1}=NgFEVD5;
end
out=zeros(size(NgFEVD5Cell,1),6);
for i=1:1:size(NgFEVD5Cell,1)
    out(i,1)=NgFEVD5Cell{i,1}(1,2);
    out(i,2)=NgFEVD5Cell{i,1}(1,3);
    out(i,3)=NgFEVD5Cell{i,1}(2,1);
    out(i,4)=NgFEVD5Cell{i,1}(2,3);
    out(i,5)=NgFEVD5Cell{i,1}(3,1);
    out(i,6)=NgFEVD5Cell{i,1}(3,2);
end
t1=tFinal(201:end);
plot(t1,NgFEVD5_Sum);
xlim([min(t1),max(t1)]);
datetick('x','yyyy','keeplimits');
legend('TSI');
FromSeries=[];ToSeries=[];NetSeries=[];
for i=1:m
    NGFEVD=NgFEVD5Cell{i,1};
    for j=1:n
        FromTo(j,1)=sum(NGFEVD(:,j))-NGFEVD(j,j);
        FromTo(j,2)=sum(NGFEVD(j,:))-NGFEVD(j,j);
        FromTo(j,3)=FromTo(j,1)-FromTo(j,2);
    end
    ToSeries(i,:)=FromTo(:,1)';
    FromSeries(i,:)=FromTo(:,2)';
    NetSeries(i,:)=FromTo(:,3)';
end
Tlayout=tiledlayout(3,1,'TileSpacing','Compact','Padding','compact');
for i=1:3
    nexttile;
    plot(t1,ToSeries(:,i)/100,'-r',t1,FromSeries(:,i)/100,'-.g',t1,NetSeries(:,i)/100,'--b');
    Xlim=get(gca,'Xlim');
    hold on
    plot(Xlim,[0,0],':k');
    xlim([min(t1),max(t1)]);
    datetick('x','yyyy','keeplimits');
    title(Head{1,i+1},'FontSize',6);
    legend('To','From','Net')
end