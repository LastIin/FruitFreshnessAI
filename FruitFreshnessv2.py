import requests
import zipfile
from pathlib import Path

import os
import pathlib
import random
from PIL import Image

import numpy as np
import matplotlib.pyplot as plt

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms
from typing import Tuple, Dict, List

from torchinfo import summary # pip install torchinfo
from tqdm.auto import tqdm
from timeit import default_timer as timer
# Saving and loading a model
from pathlib import Path
"""
Windows "bootstrapping phase" fix - how this file is organized:
When a DataLoader uses workers (num_workers > 0), Windows starts every worker as a brand-new
Python process that re-imports this file from the top. So:
  1. Everything at the top level of this file is only imports, settings and
     function/class DEFINITIONS (safe to re-run in every worker).
  2. Everything that actually RUNS (download, plots, dataloaders, training...) lives inside
     main(), which is only called under 'if __name__ == "__main__":' at the very bottom.
     Worker processes skip that part, so they no longer try to start more workers.
"""

device = "cuda" if torch.cuda.is_available() else "cpu"

# Number of DataLoader worker processes (used by every DataLoader below).
# 0 = load the data in the main process (what you had before).
# Now that the code is guarded, you can raise it (e.g. 2 or 4) without the Windows error.
NUM_WORKERS = 4

# ---------------------------------------------------------------
# Definitions (functions and classes)
# ---------------------------------------------------------------

def walk_through_dir(dir_path):
    """
    Walks through dir_path returning its contents.
    Args: 
        dir_path(str or pathlib.Path): target directory
    Returns:
    A print of number of subdirectories in dir_path
    number of images(files) in each subdirectory
    name of each subdirectory
    """
    for dirpath, dirnames, filenames in os.walk(dir_path):
        print(f"There are {len(dirnames)} directories and {len(filenames)} images in '{dirpath}'.")

def plot_transformed_images(image_paths, transform, n=3, seed=42):
    """Plots a series of random images from image_paths.
    Will open n image paths from image_paths, transform them 
    with trasnform and plot them side by side.
    
    Args:
        image_paths (list): list of targe image paths.
        transform (Pytorch Transforms): Transforms to apply to images.
        n (int, optional): Number of images to plot. Defaults to 3.
        seed( int, optional): Random see for the random generator. Defaults to 42.
    """
    random.seed(seed)
    random_image_paths = random.sample(image_paths, k=n)
    for image_path in random_image_paths:
        with Image.open(image_path) as f:
            fig, ax = plt.subplots(1,2)
            ax[0].imshow(f)
            ax[0].set_title(f"Original \nSize: {f.size}")
            ax[0].axis("off")

            # Transform and plot image
            # Note: permute() will change shape of image to suit matplotlib
            # (PyTorch default is [C, H, W] but Matplotlib is [H, W, C])
            transformed_image = transform(f).permute(1,2,0)
            ax[1].imshow(transformed_image)
            ax[1].set_title(f"Transformed \nSize: {transformed_image.shape}")
            ax[1].axis("off")

            fig.suptitle(f"Class: {image_path.parent.stem}", fontsize=16)

def find_classes(directory: str) -> Tuple[List[str], Dict[str,int]]:
    """Finds the class folder names in a target directory."""
    # 1. Get the class names by scanning the target directory
    classes = sorted(entry.name for entry in os.scandir(directory) if entry.is_dir())

    # 2. Raise an error if class names could not be found
    if not classes:
        raise FileNotFoundError(f"Couldn't find any classes in{directory}... please check file structure.")

    # 3. Create a dictionary of index labels (computers prefer numbers rather than strings as labels)
    class_to_idx = {cls_name: i for i, cls_name in enumerate(classes)}
    return classes, class_to_idx

"""
Creating a custom 'Dataset' to replicate 'ImageFolder'
Custom data goals:
1. Subclass 'Torch.utils.data.Dataset'
2. Init our sublcass with a target directory (the directory we'd like to get data from)
as well as a transform if we'd like to transform our data.
3. Create several attributes:
    paths - paths of our images
    transform - the transform we'd like to use
    classes - a list of the target classes
    class_to_idx - a dict of the target classes mapped to integer labels
4. Create a function to load_images(), this function will open an image
5. Overwrite the __len()__ method to return the length of our dataset
6. Overwrite the __getitem()__ method to return a given sample when passed an index
"""

#1. Subclass torch utils.data.Dataset
class ImageFolderCustom(Dataset):
    # 2. Initialize our custom dataset
    def __init__(self,
                 targ_dir: str,
                 transform=None):
        # 3. Create class attributes
        # Get all of the image paths
        self.paths = list (pathlib.Path(targ_dir).glob("*/*.jpg"))
        # Setup Transform
        self.transform = transform
        # Create classes and class_to_idx attributes
        self.classes, self.class_to_idx = find_classes(targ_dir)

    # 4. Make function to load images
    def load_image(self, index: int) -> Image.Image:
        "Opens an image via a path and returns it."
        image_path = self.paths[index]
        # .convert("RGB") makes sure every image has 3 color channels (like ImageFolder does),
        # a single grayscale jpg would otherwise break batching in the DataLoader
        return Image.open(image_path).convert("RGB")
    
    # 5. Overwrite the __len__() method (optional but recommended for subclasses of torch.utils.data.Dataset)
    def __len__(self) -> int:
        "Returns the total number of samples."
        return len(self.paths)
    
    # 6. Overwrite the __getitem__() method (required for subclasses of torch.utils.data.Dataset)
    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        "Returns one sample of data, data and label (X, y)."
        img = self.load_image(index)
        class_name  = self.paths[index].parent.name # expects path in data_folder/class_name/image.jpeg
        class_idx = self.class_to_idx[class_name]

        # Transform if necessary
        if self.transform:
            return self.transform(img), class_idx # return data, label (X, y)
        else:
            return img, class_idx # return data, label (X, y)

"""
Creating a function to display random images
1. Take in a Dataset and a number of other parameters such as classes (the names of our target classes), the number of images to display (n) and a random seed.
2. To prevent the display getting out of hand, we'll cap n at 10 images.
3. Set the random seed for reproducible plots (if seed is set).
4. Get a list of random sample indexes (we can use Python's random.sample() for this) to plot.
5. Setup a matplotlib plot.
6. Loop through the random sample indexes found in step 4 and plot them with matplotlib.
7. Make sure the sample images are of shape HWC (height, width, color channels) so we can plot them.
"""
# 1. Take in a Dataset as well as a list of class names
def display_random_images(dataset: torch.utils.data.dataset.Dataset,
                          classes: List[str] = None,
                          n: int = 10,
                          display_shape: bool = True,
                          seed: int = None):
    
    # 2. Adjust display if n too high
    if n > 10:
        n = 10
        display_shape = False
        print(f"For display purposes, n shouldn't be larger than 10, setting to 10 and removing shape display.")
    
    # 3. Set random seed
    if seed:
        random.seed(seed)

    # 4. Get random sample indexes
    random_samples_idx = random.sample(range(len(dataset)), k=n)

    # 5. Setup plot
    plt.figure(figsize=(16, 8))

    # 6. Loop through samples and display random samples 
    for i, targ_sample in enumerate(random_samples_idx):
        targ_image, targ_label = dataset[targ_sample][0], dataset[targ_sample][1]

        # 7. Adjust image tensor shape for plotting: [color_channels, height, width] -> [color_channels, height, width]
        targ_image_adjust = targ_image.permute(1, 2, 0)

        # Plot adjusted samples
        plt.subplot(1, n, i+1)
        plt.imshow(targ_image_adjust)
        plt.axis("off")
        title = "" # default title, so plt.title(title) still works if no class names are passed in
        if classes:
            title = f"class: {classes[targ_label]}"
            if display_shape:
                title = title + f"\nshape: {targ_image_adjust.shape}"
        plt.title(title)
    # plt.show()

class TinyVGG(nn.Module):
    """
    Model architecture copying TinyVGG from CNN explainer
    """
    def __init__(self,input_shape:int,
                 hidden_units:int,
                 output_shape:int) -> None:
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(in_channels=input_shape, 
                      out_channels=hidden_units, 
                      kernel_size=3, # how big is the square that's going over the image?
                      stride=1, # default
                      padding=1), # options = "valid" (no padding) or "same" (output has same shape as input) or int for specific number 
            # nn.BatchNorm2d(num_features=hidden_units), Caused over fitting
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units, 
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=2,
                      padding=1),
            # nn.BatchNorm2d(num_features=hidden_units), Caused over fitting
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2) # default stride value is same as kernel_size
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1, 
                      padding=1),
            # nn.BatchNorm2d(num_features=hidden_units), Caused over fitting
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_units,
                      out_channels=hidden_units,
                      kernel_size=3,
                      stride=1,
                      padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2,
                         stride=2) #default stride value is same as kernel_size
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((8,8)),
            nn.Flatten(),
            nn.Linear(in_features=hidden_units*64,
                      out_features=hidden_units*64),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            # Shape is flattened because each layer of our network compresses and changes the shape of our input data.
            nn.Linear(in_features=hidden_units*64,
                      out_features=output_shape)
        )
    def forward(self, x: torch.Tensor):
        #x = self.conv_block_1(x)
        #print(x.shape)
        #x = self.conv_block_2(x)
        #print(x.shape)
        #x = self.classifier(x)
        #print(x.shape)
        #return x
        return self.classifier(self.conv_block_2(self.conv_block_1(x)))

"""Creating Train and test loop functions

train_step() - takes in a model and dataloader and trtains the model on the dataloader
test_step() - takes in a model and dataloader and evaluates the model on the data loader
"""

def train_step(model: torch.nn.Module,
               dataloader: torch.utils.data.DataLoader,
               loss_fn: torch.nn.Module,
               optimizer:torch.optim.Optimizer,
               device=device):
    # Put model in train mode
    model.train()

    # Setup train loss and train accuracy values
    train_loss, train_acc = 0, 0

    # Loop through data loader data batches
    for batch, (X,y) in enumerate(dataloader):
        #Send data to the target device
        X, y = X.to(device), y.to(device)

        #1. Forward pass
        y_pred = model(X) # output model logits

        #2. Calculate the loss
        loss = loss_fn(y_pred,y)
        train_loss += loss.item()

        # 3. Optimizer zero grad
        optimizer.zero_grad()

        # 4. Loss backward
        loss.backward()

        # 5. Optimizer step
        optimizer.step()

        # Calculate accuracy metric
        y_pred_class = torch.argmax(torch.softmax(y_pred,dim=1), dim=1)
        train_acc += (y_pred_class==y).sum().item()/len(y_pred)

    #Adjust metrics to get average loss and accuracy per batch
    train_loss = train_loss / len(dataloader)
    train_acc = train_acc / len(dataloader)
    return train_loss, train_acc

# Test step
def test_step(model: torch.nn.Module,
              dataloader: torch.utils.data.DataLoader,
              loss_fn: torch.nn.Module,
              device=device):
    # Put model in eval mode
    model.eval()

    # Setup test loss and test accuracy values
    test_loss, test_acc = 0,0

    # Turn on inference mode
    with torch.inference_mode():
        #Loop through DataLoader batches
        for batch, (X, y) in enumerate(dataloader):
            #Send data to the target device
            X, y = X.to(device), y.to(device)

            # 1. Forward pass
            test_pred_logits = model(X)

            # 2. Calculate the loss
            loss = loss_fn(test_pred_logits, y)
            test_loss += loss.item()

            # Calculate the accuracy
            test_pred_labels = test_pred_logits.argmax(dim=1)
            test_acc += ((test_pred_labels == y).sum().item()/len(test_pred_labels))

        # Adjust metrics to get average loss and accuracy per batch
        test_loss = test_loss / len(dataloader)
        test_acc = test_acc / len(dataloader)
        return test_loss, test_acc

def train (model: torch.nn.Module,
           train_dataloader: torch.utils.data.DataLoader,
           test_dataloader: torch.utils.data.DataLoader,
           optimizer: torch.optim.Optimizer,
           loss_fn: torch.nn.Module = nn.CrossEntropyLoss(),
           epochs: int = 5,
           device=device):

    # 2. Create empty results dictionary
    results = {"train_loss": [],
               "train_acc": [],
               "test_loss": [],
               "test_acc": []}

    # 3. Loop through training and testing steps for a number of epochs

    for epoch in tqdm(range(epochs)):
        train_loss, train_acc = train_step(model=model,
                                           dataloader = train_dataloader,
                                           loss_fn=loss_fn,
                                           optimizer=optimizer,
                                           device=device)
        test_loss, test_acc = test_step(model=model,
                                            dataloader=test_dataloader,
                                            loss_fn=loss_fn,
                                            device=device)
        # 4. Print out what's happening
        print(f"Epoch: {epoch} | Train loss: {train_loss:.4f} | Train acc: {train_acc:.4f} | Test loss: {test_loss:.4f} | Test acc: {test_acc:.4f}")

        # 5. Update results dictionary
        results["train_loss"].append(train_loss)
        results["train_acc"].append(train_acc)
        results["test_loss"].append(test_loss)
        results["test_acc"].append(test_acc)

    #6. Return the filled results at the end of the epochs
    return results

"""
Plotting Loss Curves of Model_0
Loss = y-axis
Steps = x-axis
A loss curve is a way of tracking your model's progress over time
"""

def plot_loss_curves(results: Dict[str, List[float]]):
    """Plots training curves of a results dictionary."""
    # Get the loss values of the results dictionary(training and test)
    loss = results["train_loss"]
    test_loss = results["test_loss"]

    # Get accuracy vakues of the results dictionary (training and test)
    accuracy = results["train_acc"]
    test_accuracy = results["test_acc"]

    # Figure out how many epochs there were
    epochs = range(len(results["train_loss"]))

    # Setup a plot
    plt.figure(figsize=(15,7))

    # Plot the loss
    plt.subplot(1,2,1)
    plt.plot(epochs, loss, label="train_loss")
    plt.plot(epochs,test_loss, label="test_loss")
    plt.title("Loss")
    plt.xlabel("Epochs")
    plt.legend()

    # Plot the accuracy
    plt.subplot(1,2,2)
    plt.plot(epochs, accuracy, label="train_accuracy")
    plt.plot(epochs, test_accuracy, label="test_accuracy")
    plt.title("Accuracy")
    plt.xlabel("Epochs")
    plt.legend();

def saveModel(MODEL_NAME: str, model_num: TinyVGG):
    #1. Create models directory
    MODEL_PATH = Path("models")
    MODEL_PATH.mkdir(parents=True, exist_ok=True)

    # 2. Create model save path
    #MODEL_NAME = "Insert a name of model"
    MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME

    # 3. Save the model state dict
    print(f"Saving model to: {MODEL_SAVE_PATH}")
    torch.save(obj=model_num.state_dict(),
            f=MODEL_SAVE_PATH)

def loadModel(MODEL_NAME: str,
              test_dataloader: torch.utils.data.DataLoader,
              output_shape: int = 6,
              input_shape: int = 3,
              hidden_units: int = 10) -> TinyVGG:
    #Load a PyTorch
    MODEL_PATH = Path("models")

    # 2. Create model save path
    #MODEL_NAME = "Insert a name of model"
    MODEL_SAVE_PATH = MODEL_PATH / MODEL_NAME
    if not MODEL_SAVE_PATH.is_file():
        raise FileNotFoundError(f"Couldn't find a saved model at {MODEL_SAVE_PATH}... did you run saveModel first?")

    # Create a new instance with the SAME architecture that was saved
    # (the sizes must match the trained model or load_state_dict will fail)
    loaded_model = TinyVGG(input_shape=input_shape,
                             hidden_units=hidden_units,
                             output_shape=output_shape)

    # Load the save model_1 state_dict
    # map_location=device lets a model saved on a GPU load on a CPU-only machine (and vice versa)
    loaded_model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))

    loaded_model.to(device)
    print(next(loaded_model.parameters()).device)
    # print(loaded_model.state_dict())   # prints every weight (thousands of numbers), uncomment only if you want that

    # Evaluate loaded model
    loaded_model.eval()
    X_test, y_test = next(iter(test_dataloader)) # X_test = one batch of test images, y_test = their true labels
    X_test = X_test.to(device)                   # images must be on the same device as the model
    with torch.inference_mode():
        loaded_model_preds = loaded_model (X_test)

    # Quick sanity check: predicted class index vs the true class index for the first 10 images
    print("Predicted:", loaded_model_preds.argmax(dim=1)[:10].cpu().tolist())
    print("Actual:   ", y_test[:10].tolist())
    return loaded_model

#Visualizes the prediction from the chosen model onto 1 given jpeg
def pred_and_plot_image(model: torch.nn.Module, 
                        image_path: str, 
                        class_names: List[str] = None, 
                        transform=None,
                        device: torch.device = device):
    """Makes a prediction on a target image and plots the image with its prediction."""
    
    # 1. Load in image and convert the tensor values to float32
    target_image = torchvision.io.read_image(str(image_path)).type(torch.float32)
    
    # 2. Divide the image pixel values by 255 to get them between [0, 1]
    target_image = target_image / 255. 
    
    # 3. Transform if necessary
    if transform:
        target_image = transform(target_image)
    
    # 4. Make sure the model is on the target device
    model.to(device)
    
    # 5. Turn on model evaluation mode and inference mode
    model.eval()
    with torch.inference_mode():
        # Add an extra dimension to the image
        target_image = target_image.unsqueeze(dim=0)
    
        # Make a prediction on image with an extra dimension and send it to the target device
        target_image_pred = model(target_image.to(device))
        
    # 6. Convert logits -> prediction probabilities (using torch.softmax() for multi-class classification)
    target_image_pred_probs = torch.softmax(target_image_pred, dim=1)

    # 7. Convert prediction probabilities -> prediction labels
    target_image_pred_label = torch.argmax(target_image_pred_probs, dim=1)
    
    # 8. Plot the image alongside the prediction and prediction probability
    plt.imshow(target_image.squeeze().permute(1, 2, 0)) # make sure it's the right size for matplotlib
    if class_names:
        title = f"Pred: {class_names[target_image_pred_label.cpu()]} | Prob: {target_image_pred_probs.max().cpu():.3f}"
    else: 
        title = f"Pred: {target_image_pred_label} | Prob: {target_image_pred_probs.max().cpu():.3f}"
    plt.title(title)
    plt.axis(False);
# ---------------------------------------------------------------
# Everything that RUNS goes inside main()
# ---------------------------------------------------------------

def main():
    #Setup path to a data folder
    data_path = Path("data/")
    image_path = data_path / "Fruits_clean"

    # If the image folder doesn't exist, download it and prepare it...
    if (image_path / "train").is_dir():
        print(f"{image_path} directory already exists... skipping download")
    else:
        print(f"{image_path} does not exist, creating one...")
        data_path.mkdir(parents=True, exist_ok=True)

        with open(data_path / "Fruits_clean.zip", "wb") as f:
            request = requests.get("https://github.com/LastIin/FruitFreshnessAI/raw/main/data/Fruits_clean.zip")
            request.raise_for_status() # stops witha  clear error if the download fails
            print("Downloading apple, banana, and strawberry data...")
            f.write(request.content)

        with zipfile.ZipFile(data_path / "Fruits_clean.zip", "r") as zip_ref:
            print("Unzipping apple, banana, and strawberry data...")
            zip_ref.extractall(data_path)

    walk_through_dir(image_path)

    # Setup train, validiation, testing paths
    train_dir = image_path / "train"
    test_dir = image_path / "test"
    validation_dir = image_path / "val"
    print(train_dir, test_dir, validation_dir)

    # Set seed
    random.seed(42) 

    # 1. Get all image paths (* means "any combination")
    image_path_list = list(image_path.glob("*/*/*.jpg"))

    # 2. Get random image path
    random_image_path = random.choice(image_path_list)

    # 3. Get image class from path name (the image class is the name of the directory where the image is stored)
    image_class = random_image_path.parent.stem

    #4. Open image
    img = Image.open(random_image_path)

    # 5. Print metadata
    print(f"Random image path:{random_image_path}")
    print(f"Image_class: {image_class}")
    print(f"Image height: {img.height}")
    print(f"Image width: {img.width}")
    print(img)
    img.show()

    # Turn the image into an array
    img_as_array = np.asarray(img)

    # Plot the image with matplotlib
    plt.figure(figsize=(10,7))
    plt.imshow(img_as_array)
    plt.title(f"Image class: {image_class} | Image shape: {img_as_array.shape} -> [height, width, color_channels]")
    plt.axis(False);
    # plt.show()

    data_transform = transforms.Compose([
        # REsize the images to 64x64
        transforms.Resize(size=(64,64)),
        # Flip the images randomly on the horizontal
        transforms.RandomHorizontalFlip(p=0.5), # p = probability of flip, 0.5 = 50% chance
        # Turn the image into a torch.Tensor
        transforms.ToTensor() # this also converts all pixel values from 0 to 255 to e between 0.0 and 1.0
    ])

    plot_transformed_images(image_path_list,
                             transform=data_transform,
                             n=3)
    # plt.show()

    # Use ImageFolder to create dataset(s)
    train_data = datasets.ImageFolder(root=train_dir, # target folder of images
                                      transform=data_transform, # transforms to perform on data (images)
                                      target_transform=None) # transforms to perform on labels (if necessary)

    test_data = datasets.ImageFolder(root=test_dir, 
                                     transform=data_transform)

    print(f"Train data:\n{train_data}\nTest data:\n{test_data}")

    #Get class names as a list
    class_names = train_data.classes

    # Can also get class names as a dict
    class_dict = train_data.class_to_idx

    # Loading image data with a custom Dataset
    print(train_data.classes, train_data.class_to_idx)

    target_directory = train_dir
    print(f"Target dir: {target_directory}")

    # Get teh class anmes from target directory
    class_names_found = sorted([entry.name for entry in list(os.scandir(target_directory))])
    print(class_names_found)

    # Create a transform
    # Augment train data
    train_transforms = transforms.Compose([
        transforms.Resize(size=(64, 64)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor()
    ])

    # Don't augment test data, only reshape
    test_transforms = transforms.Compose([
        transforms.Resize(size=(64, 64)),
        transforms.ToTensor()
    ])

    train_data_custom = ImageFolderCustom(targ_dir=train_dir, 
                                          transform=train_transforms)
    test_data_custom = ImageFolderCustom(targ_dir=test_dir, 
                                         transform=test_transforms)
    print(len(train_data), len(train_data_custom), len(test_data), len(test_data_custom))
    print(train_data_custom.classes)

    # Checking equality  amongst our custom Dataset and ImageFolder Dataset
    print(train_data_custom.classes == train_data.classes)
    print(test_data_custom.classes == test_data.classes)

    display_random_images(train_data_custom,
                          n=12,
                          classes=class_names,
                          seed=42)

    BATCH_SIZE = 32
    train_dataloader_custom = DataLoader(dataset=train_data_custom,
                                         batch_size=BATCH_SIZE,
                                         num_workers=NUM_WORKERS,
                                         shuffle=True)
    test_dataloader_custom = DataLoader(dataset=test_data_custom,
                                         batch_size=BATCH_SIZE,
                                         num_workers=NUM_WORKERS,
                                         shuffle=False)

    # Get image and label from custom dataloader
    img_custom, label_custom = next(iter(train_dataloader_custom))

    # Batch size will now be 1, try changing the batch_size parameter above and see what happens
    print(f"Image shape: {img_custom.shape} -> [batch_size, color_channels, height, width]")
    print(f"Label shape: {label_custom.shape}")

    train_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.TrivialAugmentWide(num_magnitude_bins=31), # how intense the augments will apply
        transforms.ToTensor() # use ToTensor() last to get everything between 0 & 1
    ])

    # Don't need to perform augmentation on the test data
    test_transforms = transforms.Compose([
        transforms.Resize((224, 224)), 
        transforms.ToTensor()
    ])

    #Get all image paths
    image_path_list = list(image_path.glob("*/*/*.jpg"))

    # Plot random images
    plot_transformed_images(
        image_paths=image_path_list,
        transform=train_transforms,
        n=3,
        seed=None
    )
    # plt.show()

    # Creating a simple transform
    simple_transform = transforms.Compose([
        transforms.Resize(size=(224,224)),
        transforms.ToTensor()
    ])

    #1. Load and transform data
    train_data_simple = datasets.ImageFolder(root=train_dir,
                                             transform=simple_transform)
    test_data_simple = datasets.ImageFolder(root=test_dir,
                                            transform=simple_transform)

    # 2. Turn the datasets into DataLoader

    #setup batch size and number of works
    BATCH_SIZE = 32

    #Create DataLoader's
    train_data_simple = DataLoader(dataset=train_data_simple,
                                    batch_size=BATCH_SIZE, 
                                    shuffle=True, 
                                    num_workers=NUM_WORKERS)

    test_dataloader_simple = DataLoader(dataset=test_data_simple, 
                                        batch_size=BATCH_SIZE, 
                                        shuffle=False, 
                                        num_workers=NUM_WORKERS)

    torch.manual_seed(42)
    model_0 = TinyVGG(input_shape=3,
                      hidden_units=10,
                      output_shape=len(class_names)).to(device)
    print(model_0)
    # Trying a forward pass on a single image(to test model)
    # Get a single image batch
    image_batch, label_batch = next(iter(train_dataloader_custom))
    print(image_batch.shape,label_batch.shape)
    print(model_0(image_batch.to(device)))

    """
    Using torch.info to get an idea of the shapes going through simple model
    """
    # pip install torchinfo

    summary(model_0, input_size=[1,3,64,64]) # Can change the input size for later once we can scale it up

    # Set random seeds
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # Set number of epochs
    NUM_EPOCHS = 12

    # Recreate an instance of TinyVGG
    model_0 = TinyVGG(input_shape = 3, # number of color channels of our target images
                      hidden_units=10,
                      output_shape=len(train_data.classes)).to(device)
    # Setup loss function and optimizer
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(params=model_0.parameters(),
                                 lr=0.001)

    
    # Start the timer
    from timeit import default_timer as timer
    start_time = timer()

    # Train model_0
    model_0_results = train(model=model_0,
                            train_dataloader=train_data_simple,
                            test_dataloader=test_dataloader_simple,
                            optimizer=optimizer,
                            loss_fn=loss_fn,
                            epochs=NUM_EPOCHS)
    # End the timer and print out how long it took
    end_time = timer()
    print(f"Total training time: {end_time-start_time:.3f} seconds")
    

    # Get model_0_results keys
    # print(model_0_results.keys())

    plot_loss_curves(model_0_results)
    #plt.show()
    saveModel("fruit_model_0_ver1.3.pth", model_0)

    """
    Model 1 Creating train and test Dataset's and DataLoaders with data augmentation
    """
    train_transform_trivial = transforms.Compose([
                                                transforms.Resize(size=(64,64)),
                                                transforms.TrivialAugmentWide(num_magnitude_bins=31),
                                                transforms.ToTensor()
    ])
    test_transform_simple = transforms.Compose([
                                                transforms.Resize(size=(64,64)),
                                                transforms.ToTensor()
    ])

    # turn image folders into Datasets
    train_data_augmented = datasets.ImageFolder(root=train_dir,
                                                transform=train_transform_trivial)
    test_data_simple = datasets.ImageFolder(root=test_dir,
                                            transform=test_transform_simple)

    # Turn our Datasets into DataLoaders
    BATCH_SIZE = 32
    torch.manual_seed(42)

    train_dataloader_augmented = DataLoader(dataset=train_data_augmented,
                                            batch_size=BATCH_SIZE,
                                            shuffle=True,
                                            num_workers=NUM_WORKERS)
    test_dataloader_simple = DataLoader(dataset=test_data_simple,
                                        batch_size=BATCH_SIZE,
                                        shuffle=False,
                                        num_workers=NUM_WORKERS)

    """
    Construct and train model 1
    Same model architecture, but with augmented training data
    """
    torch.manual_seed(42)
    model_1 = TinyVGG(input_shape=3,
                      hidden_units=10,
                      output_shape=len(train_data_augmented.classes)).to(device)

    # Set random seeds
    torch.manual_seed(42)
    torch.cuda.manual_seed(42)

    # Number of epochs
    NUM_EPOCHS = 0

    # Loss function
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(params=model_1.parameters(),
                                 lr=0.001)

    # Start the timer
    start_time = timer()

    # Train model 1
    model_1_results = train(model=model_1,
                            train_dataloader=train_dataloader_augmented,
                            test_dataloader=test_dataloader_simple,
                            optimizer=optimizer,
                            loss_fn=loss_fn,
                            epochs=NUM_EPOCHS,
                            device=device)
    end_time = timer()
    print(f"Total training time for model_1: {end_time-start_time:.3f} seconds")

    plot_loss_curves(model_1_results)
    #saveModel("fruit_model_1_ver1.1.pth", model_1)
    plt.show()


    """
    Providing banana's not in dataset
    """
    # Download custom image
    # Setup custom image path
    custom_image_path = data_path / "Banana_1.jpg"

    # Download the image if it doesn't already exist
    if not custom_image_path.is_file():
        with open(custom_image_path, "wb") as f:
            # When downloading from GitHub, need to use the "raw" file link
            request = requests.get("https://github.com/LastIin/FruitFreshnessAI/blob/main/Banana_1.jpg?raw=true")
            print(f"Downloading {custom_image_path}...")
            f.write(request.content)
    else:
        print(f"{custom_image_path} already exists, skipping download.")

    # Read in custom image and conver the tensor values to float32
    custom_image = torchvision.io.read_image(str(custom_image_path)).type(torch.float32)

    # Divide the image pixel values by 255 to get them between [0,1]
    custom_image = custom_image / 255
    # Print out image data
    print(f"Custom image tensor:\n{custom_image}\n")
    print(f"Custom image shape: {custom_image.shape}\n")
    print(f"Custom image dtype: {custom_image.dtype}")

    plt.imshow(custom_image.permute(1,2,0)) # need to permute image dimensions from CHW --> HWC otherwise matplotlib will error
    plt.title(f"Image shape: {custom_image.shape}")
    plt.axis(False);
    plt.show()

    # Create transform pipleine to resize image
    custom_image_transform = transforms.Compose([
        transforms.Resize((224, 224))
    ])

    # Transform target image
    custom_image_transformed = custom_image_transform(custom_image)

    # Print out original shape and new shape
    print(f"Original shape: {custom_image.shape}")
    print(f"New shape: {custom_image_transformed.shape}")

    model_0.eval()
    with torch.inference_mode():
        # Add an extra dimension to image
        custom_image_transformed_with_batch_size = custom_image_transformed.unsqueeze(dim=0)
        
        # Print out different shapes
        print(f"Custom image transformed shape: {custom_image_transformed.shape}")
        print(f"Unsqueezed custom image shape: {custom_image_transformed_with_batch_size.shape}")
        
        # Make a prediction on image with an extra dimension
        custom_image_pred = model_0(custom_image_transformed.unsqueeze(dim=0).to(device))
    
    # Print out prediction logits
    print(f"Prediction logits: {custom_image_pred}")

    # Convert logits -> prediction probabilities (using torch.softmax() for multi-class classification)
    custom_image_pred_probs = torch.softmax(custom_image_pred, dim=1)
    print(f"Prediction probabilities: {custom_image_pred_probs}")

    # Convert prediction probabilities -> prediction labels
    custom_image_pred_label = torch.argmax(custom_image_pred_probs, dim=1)
    print(f"Prediction label: {custom_image_pred_label}")

    custom_image_pred_class = class_names[custom_image_pred_label.cpu()] # put pred label to CPU, otherwise will error
    print(f"Banana_1 is: {custom_image_pred_class}")

    pred_and_plot_image(model=model_0,
                    image_path=custom_image_path,
                    class_names=class_names,
                    transform=custom_image_transform,
                    device=device)

#Banana2
    custom_image_path = data_path / "Banana_2.jpg"

        # Download the image if it doesn't already exist
    if not custom_image_path.is_file():
        with open(custom_image_path, "wb") as f:
            # When downloading from GitHub, need to use the "raw" file link
            request = requests.get("https://github.com/LastIin/FruitFreshnessAI/blob/main/Banana_2.jpg?raw=true")
            print(f"Downloading {custom_image_path}...")
            f.write(request.content)
    else:
        print(f"{custom_image_path} already exists, skipping download.")

    # Read in custom image and conver the tensor values to float32
    custom_image = torchvision.io.read_image(str(custom_image_path)).type(torch.float32)

    # Divide the image pixel values by 255 to get them between [0,1]
    custom_image = custom_image / 255
    # Print out image data
    print(f"Custom image tensor:\n{custom_image}\n")
    print(f"Custom image shape: {custom_image.shape}\n")
    print(f"Custom image dtype: {custom_image.dtype}")

    plt.imshow(custom_image.permute(1,2,0)) # need to permute image dimensions from CHW --> HWC otherwise matplotlib will error
    plt.title(f"Image shape: {custom_image.shape}")
    plt.axis(False);
    plt.show()

    # Create transform pipleine to resize image
    custom_image_transform = transforms.Compose([
        transforms.Resize((224, 224))
    ])

    # Transform target image
    custom_image_transformed = custom_image_transform(custom_image)

    # Print out original shape and new shape
    print(f"Original shape: {custom_image.shape}")
    print(f"New shape: {custom_image_transformed.shape}")

    model_0.eval()
    with torch.inference_mode():
        # Add an extra dimension to image
        custom_image_transformed_with_batch_size = custom_image_transformed.unsqueeze(dim=0)
            
        # Print out different shapes
        print(f"Custom image transformed shape: {custom_image_transformed.shape}")
        print(f"Unsqueezed custom image shape: {custom_image_transformed_with_batch_size.shape}")
            
        # Make a prediction on image with an extra dimension
        custom_image_pred = model_0(custom_image_transformed.unsqueeze(dim=0).to(device))
        
    # Print out prediction logits
    print(f"Prediction logits: {custom_image_pred}")

    # Convert logits -> prediction probabilities (using torch.softmax() for multi-class classification)
    custom_image_pred_probs = torch.softmax(custom_image_pred, dim=1)
    print(f"Prediction probabilities: {custom_image_pred_probs}")

    # Convert prediction probabilities -> prediction labels
    custom_image_pred_label = torch.argmax(custom_image_pred_probs, dim=1)
    print(f"Prediction label: {custom_image_pred_label}")

    custom_image_pred_class = class_names[custom_image_pred_label.cpu()] # put pred label to CPU, otherwise will error
    print(f"Banana_2 is: {custom_image_pred_class}")

    pred_and_plot_image(model=model_0,
                        image_path=custom_image_path,
                        class_names=class_names,
                        transform=custom_image_transform,
                        device=device)
    plt.show()
        
# Worker processes skip this part, so they only import the definitions above and never re-run main()
if __name__ == "__main__":
    main()
