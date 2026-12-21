This is a scratchpad that will be used as the process diary for this project. 

## 26/02/26: Humble Beginnings
Starting the project by starting the vanilla pipeline. Ugh.

First, some utils to make things easier.
### img_resizer.py
Takes source image, resizes and crops it so it's ``512x512px``. It crops to the center. If anyone wants something more specific than that, they are more than welcome to crop their own image.

### interactive_mask_maker.py
Masks are more fun when they completely "remove" an object. Since this is not a computer vision (or image processing) course, I will not be using some clever edge detection or object detection to create the mask. Instead, we have an interactive program that lets you create a mask by painting it on an image. Yay. 

## 27/02/26 Actually reading the papers...
To implement vanilla, I'm reading the RePaint paper. Some of the AI-generated and huggingface uses make little sense to me (what is cumprod??) so time to open things up.

I don't like this whole latent space thing.

## 01/03/26 It's running, for now

Finally I had enough time outside the shelter to ask chatGPT what the helly is wrong with my code.

Here is my output of shame:
![shameful](./readme_media/first_attempt_at_laptop.png)

and this is the source and mask
![src](./imgs/512/laptop-inside_512.jpg)
![mask](./masks/laptop-inside_512_mask.png)

My problem was ~thinking I could do this without finding more about the sd2 docs~ trying to do too many things manually. Doing the betas by myself instead of using ``prev_sample`` from the scheduler.

Now it seems that it correctly inpaints, but somewhere in the pipeline the colors misbehave. either when I display the image, or when I send it. Most likely at the end.
![inpainted but still incorrect](./readme_media/second_attempt_at_laptop.png)

Fixed it (print-debugging to figure out that src image vs uint8 so I need to change it to float) and now we got:
![at last](./readme_media/inpainted.png)

and for a good measure lets look at the masked image
![masked laptop](./readme_media/masked_laptop.png)

## 08/03/26 Possible improvements
The most obvious and glaring issue is how the model ignores the things surrounding the mask where symmetry and pattern repitition occurs.
The images of the slippers, knit samples and table would look better if we just translated some of the pixels to the mask location. Not perfect, of course, but still loads better than whatever vanilla gave us.

What if instead of a completely empty mask/ noise, we'll work with translated pixels? Maybe something like tiling the neighbours, and averaging them as we go along. This has to be mask-specific, which is miles and leagues better than "same for all" we currently have.


I'll sketch some ideas on my iPad to get a better feel as to how it could look like. I think either pixel average or a half transparency overlay of two images. We will use some noise, to make multiple results more meaningful. We'll also experiment with different noise "weight".


## 09/03/26 First improvement

I created this image on my iPad. It proed to be very difficult with the app, so I only had one mask done.

![improved mask](./readme_media/improvement.jpg)

The filled mask is having all the sides of the bounding rectangle, mirrored with gradient and noise. I forgot to use the known pixels over the mask boundary, which would probably result in an even better looking image. You can see there is a bit of noise below the right eye which comes from the masked area.

Mirroring will work wonderfully in case we have good symmetry. If we have a tiled element in our picture, it would look even better.

While I think having non-symmetrical images will result in worse outputs, considering the outputs we got so far how bad could they possibly be? 

Still need to think what to do when the surrounding rectangles are out of bounds. 
I have a few options:
1. Leave as pure noise.
    Close to what the original does
2. Ignore (use the noise from the existing images)
3. Use average of colors in the image pallette.
    This might help the image to look more visually cohesive, compared to other results where we got a whole new color (blue sweater comes to mind). 

I'll add all of the implementations to experiment with.

I initially wanted to work with a bounding rectangle, but in case I have a thin diagonal line the improvement will be nonexistant. Similarly in case I have two large blobs that are thinly connected. Fror example in the cat image: If the down most blob were connected to the upmost blob . This is an edge case I could be willing to sacrifice, but I have the power of ~god and anime~ chatGPT on my side to introduce me to python libs that already take care of that. Say hello to skimage's convex hull!

Chat informed me that I'm just reinventing Criminsi inpainting. 

## 10/03/26 Relearning Image Processing

To implement the improvement I'm planning I need to refamiliarize mysekf with image processing and especially how to do things more elegantly in python. I thought I wanted to do convex hull and more mathy stuff, but I just don't have that knowledge or aptitude for geometry, so we'll do rectangles and stay happy about it.