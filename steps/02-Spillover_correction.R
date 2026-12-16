suppressPackageStartupMessages({
  library(optparse)
  library(cytomapper)
  library(tidyverse)
  library(ijtiff)
})

# Parameters
option_list <- list(
  make_option(c("--sample_dir"), type="character", default=NULL),
  make_option(c("--panel"), type="character", default=NULL),
  make_option(c("--compmat"), type="character", default=NULL)
)
parser <- OptionParser(option_list=option_list)
args <- parse_args(parser)


# Import
stack = loadImages(paste0( args$sample_dir, '/import.tif'))
panel = read.csv(args$panel)
compmat = read.csv(args$compmat ,row.names=1)

# cytomapper name
panel$mtMassDi = paste0(panel$element,panel$atomicmass,'Di')

# Rename channels
channelNames(stack)=panel$mtMassDi
#image(t(log(stack@listData[["import"]][,,29])))

# Prep compensation matrix
compmat = compmat[rownames(compmat) %in% panel$atomicmass, colnames(compmat) %in% paste0('X',panel$atomicmass)]
rownames(compmat)=setNames(panel$mtMassDi,panel$atomicmass)[as.character(rownames(compmat))]
colnames(compmat)=setNames(panel$mtMassDi,paste0('X',panel$atomicmass))[colnames(compmat)]
compmat[is.na(compmat)]=0
compmat=compmat/100
diag(compmat) <- 1
compmat=as.matrix(compmat)

# Do compensation
stackcomp = compImage(stack, compmat, MulticoreParam(workers = 8))

# Save outputs, with additional rotation/flip
stackcomp_mat = stackcomp$import %>% imageData()
#rotate to original coords with array perm
stackcomp_mat = aperm(stackcomp_mat, c(2, 1, 3))
#save
write_tif(stackcomp_mat, path = paste0( args$sample_dir, '/corrected.tif'), overwrite = TRUE)





