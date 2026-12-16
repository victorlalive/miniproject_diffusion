# Image generation with a diffusion model on FashionMNIST

Mini-project for the Deep Learning course (14x050) at UNIGE.
Based on "Elucidating the Design Space of Diffusion-Based Generative Models" (Karras et al., 2022).

## Goal 

Train a model able to generate images that are vers similar to those on the FashionMNIST data set (a collection of 32x32 black and white images of clothes)

## What I did

**Training**: I take clean images, add Gaussian noise with a random level sigma, and train a network to remove the noise (MSE loss, Adam, lr = 1e-3, batch size 32)

**Sampling**: I start from pure noise (sigma = 80) and denoise step by step (50 steps, Euler method) to generate new images

**Improvements**:
   - the baseline model does not know the noise level. I added a conditional BatchNorm: the noise level controls the BatchNorm parameters (gamma, beta)
   - I initialized `conv2` and `conv_out` to zero
   - I used a U-Net (the image goes down from 32x32 to 8x8 and back up), so the network can see the whole shape of the clothes
   - I adjusted parameters (number of channels, epoche) to increase the similarity between the generated images and the data set 

## Results


![real vs generated](true_images.png) ![real vs generated](model_unet64_epoch150.png)

<p align="center">
  <img src="true_images.png" width="400"><br>
  <em>Real images from the FashionMNIST dataset</em>
</p> <p align="center">
  <img src="model_unet64_epoch150.png" width="400"><br>
  <em>generated images by the unet64 model (150 epoche)</em>
</p>





![real vs generated](fid.png)

![real vs generated](loss_curves.png)

## Training loss

<p align="center">
  <img src="loss_curves.png" width="600"><br>
  <em>Training loss per epoch for each model</em>
</p>