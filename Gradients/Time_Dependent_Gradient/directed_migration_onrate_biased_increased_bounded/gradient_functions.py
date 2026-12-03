import numpy as np

#Linear gradient
#find the gradient at location of where all protrusions with force on are located

def lin_grad(x_pos, grad_mag=1/2, yint=0):
  # grad_mag : slope
  grad_cue = []
  for pos in x_pos:
    if pos <= 0:
      grad_cue.append(0)
    else:
      grad_cue.append((grad_mag*pos)+yint)
  return np.array(grad_cue)

###################################################################################

#Sigmoid gradient
#find the gradient at location of where all protrusions with force on are located

def sig_grad(x_pos, k=0.05, L=80, x0=60):
  # k: logistic growth rate/steepness of curve
  # L: curve's maximum value
  # x0: sigmoid midpoint
  grad_cue = []
  for pos in x_pos:
    grad_cue.append(L/(1+np.exp(-k*(pos-x0))))
  return np.array(grad_cue)

###################################################################################

#Gaussian gradient
#find the gradient at location of where all protrusions with force on are located

def gauss_grad(x_pos, a=80, b=0, c=90):
  # a: height
  # b: peak position
  # c: width
  grad_cue = []
  for pos in x_pos:
    grad_cue.append(a*np.exp(-1*((pos-b)**2)/(2*c**2)))
  return np.array(grad_cue)
