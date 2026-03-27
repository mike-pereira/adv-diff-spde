library(Rvcg)
library(Matrix)
library(RColorBrewer)
library(fields)
library(terra)
library(rgl)
library(gifski)
library(scoringRules)
library(data.table)
library(foreach)
library(doParallel)
library(ggplot2)

source("fig_utils.R")
export=T
fig_fld="./fig/"
make_anim=T

# Colors
col_red  <- "#D62728"
col_blue <- "#0072B2"
#-------------------------------------------------------------------------------


#### Import coastlines
datFolder="/home/mpereira/Documents/Work/data/SFEM/"
clV=vect(paste0(datFolder,"coast/WorldCoastlines.shp"))
coastLines=lapply(geom(clV,list=T), function(l){
  uu=as.matrix(l[[1]][[1]],byrow=T)
  list(uu)})


## Color scales
ncolPal=64*2
colPal=colorRampPalette(rev(brewer.pal(10,"RdBu")))(128)
colf=colorRampPalette(rev(brewer.pal(10,"RdYlBu")))(128)

#--------------------------------------------------------------

## Import triangulation
nodeMat = as.matrix(read.csv("coords3D.txt",header = F,sep='\t'))
triMat = as.matrix(read.csv("ind.txt",header = F,sep='\t'))
ind_obs=as.matrix(read.csv("ind_obs_5000_seed_45.csv"))+1
coord_obs=nodeMat[ind_obs,]
msh=tmesh3d(0.99*t(nodeMat),t(triMat))

## Final number of nodes
N=nrow(nodeMat)
print(N)

## Number of time steps
Ntot=21
vmax=5

#------------------------------------------------------------------------

## Function to import data
import_dat<-function(filename,N,header=F){
  z=as.matrix(read.csv(filename,header = header))
  return(matrix(c(z),nrow=N))
}

#----------------------------------------------------------------

## Import data
z_dat=import_dat("export/dat_aod.csv",N)
z_dat = (z_dat**0.15-1)/0.15
z_dat = (z_dat-mean(z_dat))/sd(z_dat)

#----------------------------------------------------------------
#----------------------------------------------------------------

## Compare kriging all
make_plot_compar<-function(fname_d,fname_ad,fname_cond=NULL,make_anim=F,export_dir = "./img/",prefix_save="",
                           export=T,
                           addLine=T,
                           istart=1){

  #----------------------------------------------------------------
  # Import kriging Diffusion
  z_krig_d=import_dat(fname_d,N)
  Ntot=ncol(z_krig_d)
  #----------------------------------------------------------------
  # Import kriging Adv-Diffusion
  z_krig_ad=import_dat(fname_ad,N)[,1:Ntot]
  #-------------------------------------------------------------------------------
  # Corresponding data
  z_true = z_dat[,(istart-1)+1:Ntot]
  #-------------------------------------------------------------------------------

  ## Compute RMSE per time step
  rmse_d=apply(z_krig_d-z_true,2,function(x){mean(x**2)**0.5})
  rmse_all_d=mean(rmse_d**2)**0.5

  ## Compute RMSE per time step
  rmse_ad=apply(z_krig_ad-z_true,2,function(x){mean(x**2)**0.5})
  rmse_all_ad=mean(rmse_ad**2)**0.5

  ## Plot Compar RMSE
  df <- data.frame(
    time = seq_along(rmse_d)-1,
    rmse_d = rmse_d,
    rmse_ad = rmse_ad
  )
  ylim <- range(c(rmse_ad, rmse_d)) * 100
  ylim <- c(floor(ylim[1]), ceiling(ylim[2])) / 100
  label_d  <- sprintf("%.3f", rmse_all_d)
  label_ad <- sprintf("%.3f", rmse_all_ad)
  p <- ggplot(df, aes(x = time))
  if(addLine){
      p=p+geom_vline(xintercept = 10, color = "black",
                 linetype = "dashed", linewidth = 0.7)
  }
  p=p+geom_line(aes(y = rmse_d,color="Diffusion"),linewidth = 0.8)
  p=p+geom_point(aes(y = rmse_d,color="Diffusion"), size = 1.5)
  p=p+geom_line(aes(y = rmse_ad,color="Advection-Diffusion"), linewidth = 0.8)
  p=p+geom_point(aes(y = rmse_ad,color="Advection-Diffusion"), size = 1.5)
  p=p+geom_hline(yintercept = rmse_all_d,
                 linetype = "dashed",color = col_blue, linewidth = 0.6)
  p=p+geom_hline(yintercept = rmse_all_ad,
                 linetype = "dashed",color = col_red, linewidth = 0.6)
  p=p+annotate("text",x = min(df$time),y = rmse_all_d,label = label_d,
               color = col_blue,hjust = 0.6, vjust = 1.7,size = 3)
  p=p+annotate("text",x = min(df$time),y = rmse_all_ad,label = label_ad,
               color = col_red,hjust = 0.6, vjust = 1.7,size = 3)
  p=p+labs(x = "Time step", y = "Spatial RMSE")
  p=p+scale_color_manual(name = "Model", values = c("Diffusion" = col_blue, "Advection-Diffusion" = col_red))
  p=p+coord_cartesian(ylim = ylim)
  p=p+theme_minimal()
  p=p+theme(legend.position="top", legend.box = "horizontal")
  if (export) {
    ggsave(filename = paste0(fig_fld, "rmse_plot_", prefix_save, ".pdf"),plot = p,
           width = 5,height = 3)
  } else {
    print(p)
  }


  ## Export animations
  if(make_anim){
    if(prefix_save!=""){
      prefix_save=paste0(prefix_save,"_")
    }
    plot_res(z_krig_d,export_dir = export_dir,img_name = paste0(prefix_save,"krig_d"),vmax=vmax,coord_obs = coord_obs)
    plot_res(z_krig_ad,export_dir = export_dir,img_name = paste0(prefix_save,"krig_ad"),vmax=vmax,coord_obs = coord_obs)
    plot_res(z_true,export_dir = export_dir,img_name = paste0(prefix_save,"dat"),vmax=vmax,coord_obs = coord_obs)
  }

  return(list(rmse_d=rmse_d,rmse_ad=rmse_ad,
              rmse_all_d=rmse_all_d,rmse_all_ad=rmse_all_ad))

}

#-------------------------------------------------------------------------------
#-------------------------------------------------------------------------------

## Compare kriging 20 time steps
fname_d="export/krig_all_Nt_10_diff_ha_5000.csv"
fname_ad="export/krig_all_Nt_10_ha_5000.csv"
res_compar_20=make_plot_compar(fname_d,fname_ad,make_anim = make_anim,prefix_save ="time_20")
print(c(res_compar_20$rmse_all_d,res_compar_20$rmse_all_ad,(1-res_compar_20$rmse_all_ad/res_compar_20$rmse_all_d)*100))

#-------------------------------------------------------------------------------
#-------------------------------------------------------------------------------

## Compare kriging extrapolation
fname_d="export/krig_part_Nt_10_diff_ha_5000.csv"
fname_ad="export/krig_part_Nt_10_ha_5000.csv"
res_compar_part=make_plot_compar(fname_d,fname_ad,make_anim = make_anim,prefix_save ="extrap")
print(c(res_compar_part$rmse_all_d,res_compar_part$rmse_all_ad,
        (1-res_compar_part$rmse_all_ad/res_compar_part$rmse_all_d)*100))

#-------------------------------------------------------------------------------
#-------------------------------------------------------------------------------

## Compare kriging data
fname_d="export_crps/krig_all_Nt_10_diff_ha_5000.csv"
fname_ad="export_crps/krig_all_Nt_10_ha_5000.csv"
res_compar_10=make_plot_compar(fname_d,fname_ad,make_anim = make_anim,prefix_save ="time_10",addLine = F)
print(c(res_compar_10$rmse_all_d,res_compar_10$rmse_all_ad,
        (1-res_compar_10$rmse_all_ad/res_compar_10$rmse_all_d)*100))


#-------------------------------------------------------------------------------
#-------------------------------------------------------------------------------


## CRPS

Nsim=50
Ntot=11
import_big_dat<-function(fname,nrow,byrow=TRUE){
  matrix(scan(fname, sep=" "), nrow=nrow, byrow=byrow)
}

#----------------------------------------------------------------
# Import kriging Diffusion
z_sim_d=t(import_big_dat("export_crps/sim_cond_Nt_10_diff_ha_5000.csv",Nsim))
#----------------------------------------------------------------
# Import kriging Adv-Diffusion
z_sim_ad=t(import_big_dat("export_crps/sim_cond_Nt_10_ha_5000.csv",Nsim))
#-------------------------------------------------------------------------------
# Corresponding data
z_true = c(z_dat[,1:Ntot])
#-------------------------------------------------------------------------------

## Id sep
Npts=5000
set.seed(42)
id_sep=sample(1:N,Npts*32)
id_sep=matrix(id_sep,nrow = Npts)

#setup parallel backend to use many processors
compute_crps<-function(z_true,z_sim_d,id_sep,nb_clust=8,vs=F){
  cores=detectCores()
  cl <- makeCluster(nb_clust) #not to overload your computer
  registerDoParallel(cl)
  finalMatrix <- foreach(i=1:ncol(id_sep), .combine=cbind,.packages = c("scoringRules"),
                         .export = c("Ntot","N")) %dopar% {
                           id_sel=NULL
                           for(k in 0:(Ntot-1)){
                             id_sel = c(id_sel,id_sep[,i]+k*N)
                           }
                           if(!vs){
                             res=crps_sample(z_true[id_sel],z_sim_d[id_sel,])
                           }else{
                             res=vs_sample(z_true[id_sel],z_sim_d[id_sel,],p=2)
                           }
                           res
                         }
  #stop cluster
  stopCluster(cl)
  return(finalMatrix)
}

crps_d=compute_crps(z_true,z_sim_d,id_sep)
crps_ad=compute_crps(z_true,z_sim_ad,id_sep)

# Convert to long format
res_crps <- data.frame(value = c(colMeans(crps_d), colMeans(crps_ad)),
                       model = factor(rep(c("Diffusion", "Advection-Diffusion"),each = ncol(crps_d)),
                                      levels = c("Diffusion", "Advection-Diffusion")))
p=ggplot(res_crps, aes(x = model, y = value, fill = model))
p=p+geom_boxplot(width = 0.6, outlier.size = 1.5)
p=p+scale_fill_manual(values = c("Diffusion" = col_blue,"Advection-Diffusion" = col_red))
p=p+labs(x = "Model", y = "Mean CRPS over 5,000 points")
p=p+theme_minimal()
p=p+theme(legend.position = "none")
# Export or display
if (export) {
  ggsave(filename = paste0(fig_fld, "crps_boxplot", ".pdf"),plot = p,
    width = 5,height = 3)
} else {
  print(p)
}

cat("Mean CRPS Improvement: ",(1-mean(crps_ad)/mean(crps_d))*100,"\n")

if(export){
  mat_crps=cbind(colMeans(crps_d), colMeans(crps_ad))
  colnames(mat_crps)=c("Diffusion", "Advection-Diffusion")
  write.csv(mat_crps,paste0(fig_fld, "crps", ".csv"),row.names = F)
}


#-------------------------------------------------------------

## Compute Variogram score
Npairs=(Npts*Ntot)*(Npts*Ntot-1)/2
vs_d=compute_crps(z_true,z_sim_d,id_sep,vs=T)/Npairs
vs_ad=compute_crps(z_true,z_sim_ad,id_sep,vs=T)/Npairs

## Plot
res_vs <- data.frame(value = c(colMeans(vs_d), colMeans(vs_ad)),
                       model = factor(rep(c("Diffusion", "Advection-Diffusion"),each = ncol(vs_d)),
                                      levels = c("Diffusion", "Advection-Diffusion")))
p=ggplot(res_vs, aes(x = model, y = value, fill = model))
p=p+geom_boxplot(width = 0.6, outlier.size = 1.5)
p=p+scale_fill_manual(values = c("Diffusion" = col_blue,"Advection-Diffusion" = col_red))
p=p+labs(x = "Model", y = "VS over 5,000 points")
p=p+theme_minimal()
p=p+theme(legend.position = "none")
# Export or display
if (export) {
  ggsave(filename = paste0(fig_fld, "vs_boxplot", ".pdf"),plot = p,
         width = 5,height = 3)
} else {
  print(p)
}

cat("Mean vs Improvement: ",(1-mean(vs_ad)/mean(vs_d))*100,"\n")

if(export){
  mat_vs=cbind(c(vs_d),c(vs_ad))
  colnames(mat_vs)=c("Diffusion", "Advection-Diffusion")
  write.csv(mat_vs,paste0(fig_fld, "vs", ".csv"),row.names = F)
}


#-----------------------------------------

# Save conditional simulation
if(export){
  plot_res(matrix(z_sim_d[,1],ncol=Ntot),export_dir = "./img/",img_name = paste0("sim_cond_d"),vmax=vmax,
           make_gif = make_anim)
  plot_res(matrix(z_sim_ad[,1],ncol=Ntot),export_dir = "./img/",img_name = paste0("sim_cond_ad"),vmax=vmax,
           make_gif = make_anim)
}



