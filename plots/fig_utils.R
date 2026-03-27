
library(Rvcg)
library(Matrix)
library(RColorBrewer)
library(fields)
library(terra)
library(rgl)
library(gifski)

#-----------------------------------------------------------------
## Function to plot on sphere
### Arguments
### zplt : Vector containing the values, at the mesh nodes, of the function to be plotted
### msh : Mesh of the sphere
### col : Vector of colors defining the color palette
### ttl : title of the plot
### zlim : Range of values used for color bar: "range" = use the range of values of zplt (Default), "sym" = use a symetric range, or put a custom range
### windowSize : Size of the plotting window
plotMesh<-function(z,msh,col=colf,ttl="",zlim="range",windowSize=800,
                   logScale=F){
  ncolPal=length(col)
  if(logScale){
    zplt=log10(z)
    if(length(zlim)!=2) stop("In log scale, specify min and max in log10 scale")
  }else{
    zplt=z
    if(length(zlim)==2){
    }else if(zlim=="range"){
      zlim=range(zplt)
    }else if(zlim=="sym"){
      zlim=max(abs(zplt))*c(-1,1)
    }else{
      zlim=range(zplt)
    }
  }
  zplt[zplt > (zlim[2])]=zlim[2]
  zplt[zplt < (zlim[1])]=zlim[1]

  ## Ticks
  if(logScale){
    ticks <- seq(zlim[1], zlim[2], by = 1)
    tick_labels <- parse(text = paste0("10^", ticks))  # pretty math labels
  }

  brks=unique(seq(from=zlim[1],to=zlim[2],length.out=ncolPal+1))
  col.vec=col[cut(zplt,breaks = brks,labels = F,include.lowest = T)]
  shade3d(msh,meshColor = "vertices",color=col.vec,
          edges="black",
          material=list(lit=F))
  par3d(windowRect = c(0, 0, windowSize, windowSize))
  rgl.bringtotop()
  if(logScale){
    bgplot3d({
      plot.new()
      title(main = ttl, line = 0,cex.main=3)
      image.plot(legend.only = TRUE, zlim = zlim, col = col,
                 axis.args = list(cex.axis=1.5,
                                  at = ticks,            # position of ticks (in log10 space)
                                  labels = tick_labels   # displayed labels as 10^k
                 ))
    })
  }else{
    bgplot3d({
      plot.new()
      title(main = ttl, line = 0,cex.main=3)
      image.plot(legend.only = TRUE, zlim = zlim, col = col,
                 axis.args = list(cex.axis=1.75))
    })
  }
}

## Function to plot borders
### Arguments
### geom : List of polygons defining the borders
### ... : Additional arguements to be passed to the lines3d function (eg. `linewidth=3`,...)
## Import coast lines
plotBorders<-function(geom,...){
  for(k in 1:length(geom)){
    u=geom[[k]][[1]]*pi/180 ## Extract vertex coordinates of polygon
    theta=u[,1] ## long
    delta=u[,2] ## lat
    lines3d(cos(delta)*cos(theta),cos(delta)*sin(theta),sin(delta),col="black",...) ## Plot 3D lines
  }
}


## Plot results
plot_res<-function(Zsimf,export_dir="./",
                   img_name="img",
                   vmax=5,res=125,make_gif=T,delete_files=F,dt=1,coord_obs=NULL){

  prefix2="tmp_file_1_"
  prefix3="tmp_file_2_"
  export_folder = paste0(export_dir,img_name,"/")
  if(dir.exists(export_folder)){
    ## remove temporary files
    file.remove(list.files(pattern=paste0(prefix2,img_name,"_*"),path = export_folder,full.names = T))
    file.remove(list.files(pattern=paste0(prefix3,img_name,"_*"),path= export_folder,full.names = T))
    file.remove(list.files(pattern=paste0(img_name,"_*"),path = export_folder,full.names = T))
    file.remove(list.files(pattern=paste0("anim_",img_name,".gif"),path = export_folder,full.names = T))
  }else{
    dir.create(export_folder)
  }

  ## Plot
  try(close3d(),silent = T)

  Nt=ncol(Zsimf)
  for(i in 1:Nt){

    cat("Time step",i,"/",Nt,"\r")
    zplt=Zsimf[,i]

    ttl=paste0('t=',(i-1)*dt)
    plotMesh(zplt,msh,ttl=ttl,zlim=vmax*c(-1,1),col=colf)
    par3d(windowRect = c(0, 0, 800, 800)) ## Size of the window
    plotBorders(coastLines)
    if(!is.null(coord_obs)){
      points3d(coord_obs,size=2.5)
    }
    view3d(zoom = 0.7)

    M <- matrix(c(
      -0.27243030,  0.96005833, -0.06378718, 0,
      -0.96217394, -0.27193165,  0.01654737, 0,
      -0.00145914,  0.06588229,  0.99782604, 0,
      0.00000000,  0.00000000,  0.00000000, 1
    ), nrow = 4, byrow = TRUE)
    par3d(userMatrix = M)
    if(i<10){
      nm1=(paste0(img_name,"_00",i,".png"))
    }else if(i<100){
      nm1=(paste0(img_name,"_0",i,".png"))
    }else{
      nm1=(paste0(img_name,"_",i,".png"))
    }
    nm1=paste0(export_folder,nm1)
    rgl.snapshot(nm1)


    M <- matrix(c(
      0.1885696,  0.9793882370, 0.0723891,    0,
      -0.3615457,  0.0006983876, 0.9323540,    0,
      0.9130859, -0.2019851655, 0.3542255,    0,
      0.0000000,  0.0000000000, 0.0000000,    1
    ), nrow = 4, byrow = TRUE)
    par3d(userMatrix = M)
    if(i<10){
      nm2=(paste0(prefix2,img_name,"_00",i,".png"))
    }else if(i<100){
      nm2=(paste0(prefix2,img_name,"_0",i,".png"))
    }else{
      nm2=(paste0(prefix2,img_name,"_",i,".png"))
    }
    nm2=paste0(export_folder,nm2)
    rgl.snapshot(nm2)

    M <- matrix(c(
      0.65417230, -0.7474715, -0.1155177, 0,
      -0.75592864, -0.6410728, -0.1326555, 0,
      0.02510085,  0.1741027, -0.9844075, 0,
      0.00000000,  0.0000000,  0.0000000, 1
    ), nrow = 4, byrow = TRUE)
    par3d(userMatrix = M)
    if(i<10){
      nm3=(paste0(prefix3,img_name,"_00",i,".png"))
    }else if(i<100){
      nm3=(paste0(prefix3,img_name,"_0",i,".png"))
    }else{
      nm3=(paste0(prefix3,img_name,"_",i,".png"))
    }
    nm3=paste0(export_folder,nm3)
    rgl.snapshot(nm3)

    png(nm1,12,4,"in",res=res)
    rl <- lapply(list(nm2,nm3,nm1), png::readPNG)
    gl <- lapply(rl, grid::rasterGrob)
    gridExtra::grid.arrange(grobs=gl,nrow=1)
    dev.off()

    clear3d()
  }
  close3d()

  ## remove temporary files
  file.remove(list.files(pattern=paste0(prefix2,img_name,"_*"),path = export_folder,full.names = T))
  file.remove(list.files(pattern=paste0(prefix3,img_name,"_*"),path= export_folder,full.names = T))

  png_files <- list.files(pattern=paste0(img_name,"_*"),path = export_folder,full.names = T)
  if(make_gif){
    gifski(png_files, gif_file = paste0(export_folder,"anim_",img_name,".gif"),
           delay = 0.3,width = 3600,height = 1200)  # delay in seconds
  }

  if(delete_files){
    file.remove(png_files)
  }

}

