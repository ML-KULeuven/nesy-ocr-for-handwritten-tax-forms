from problog.extern import problog_export
from transformers import (
    TrOCRConfig,
    TrOCRProcessor,
    TrOCRForCausalLM,
    ViTConfig,
    ViTModel,
    VisionEncoderDecoderModel,
)
from PIL import Image
import requests
import torch
import numpy as np
import csv
import pandas as pd
import Levenshtein
import json
import time
import re



MODEL_LOADED = False
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ROOT_PATH = "/content/drive/MyDrive/OCR-with-background-knowledge-demo-development/"  # Change this to your own path
CITY_READ = None
ZIP_READ = None
DF = pd.read_csv(ROOT_PATH + "database/uscities.csv")


def load_model():
  start = time.time()
  # Download model and processor
  global processor
  global model
  processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
  model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten')
  # Configure model
  model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
  model.config.pad_token_id = processor.tokenizer.pad_token_id
  model.config.vocab_size = model.config.decoder.vocab_size
  model.to(device)
  # Set flag to true
  global MODEL_LOADED
  MODEL_LOADED = True
  end = time.time()
  print("Model is loaded ")
  print("Loading model took: ", end-start)
  standard_OCR()


def standard_OCR():
  start = time.time()
  #Load the model if needed
  if not MODEL_LOADED:
    load_model()
  result_dict = {}
  for string in ["state", "city", "zip"]:
    image = Image.open(ROOT_PATH+'images/{name}.png'.format(name=string)).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    output = model.generate(
      pixel_values.to(device),
      max_length=20,  # You can set the maximum length of the generated text
      #early_stopping=True,
    )
    written_word = processor.batch_decode(output, skip_special_tokens=True)[0]
    result_dict[string] = written_word
  for string in ["box_16", "box_17", "box_18", "box_19", "box_20", "box_21", "box_22", "box_23", "box_24"]:
    image = preprocess_image(ROOT_PATH+'images/{name}.png'.format(name=string))
    pixel_values = processor(images=image, return_tensors="pt").pixel_values
    output = model.generate(
      pixel_values.to(device),
      max_length=20,  # You can set the maximum length of the generated text
      #early_stopping=True,
    )
    written_word = processor.batch_decode(output, skip_special_tokens=True)[0]
    result_dict[string] = written_word
  filing_probabilities = []
  for string in ["single", "jointly", "mfs", "hoh", "qss"]:
    filing_probabilities.append(checkbox_probability(string))
  result_dict["filing_probabilities"] = filing_probabilities
  result_dict["spouse_or_child_name"] = spouse_or_child_name_probability()
  result_dict["spouse_name"] = spouse_name_probability()
  result_dict["spouse_donation"] = checkbox_probability("spouse_donation")
  # Write to a json
  with open(ROOT_PATH+'output_standard_OCR.json', "w") as json_file:
    json.dump(result_dict, json_file, indent=4)
  end = time.time()
  print("Standard OCR is finished, starting Neuro-Symbolic OCR... ")
  print("Standard OCR took: ", end-start)


def delete_box_edge(image_path):
    # Open the image using Pillow
    img = Image.open(image_path)

    # Convert the image to grayscale
    img_gray = img.convert('L')

    # Threshold the image to create a binary image
    thresh = img_gray.point(lambda x: 0 if x < 128 else 255)

    # Find the bounding box of the text
    bbox = thresh.getbbox()

    # Crop the image to the bounding box
    cropped_img = img.crop(bbox)

    # Calculate the center of the original image
    center_x, center_y = img.width // 2, img.height // 2

    # Calculate the offset to center the cropped image
    offset_x, offset_y = center_x - bbox[0] - bbox[2] // 2, center_y - bbox[1] - bbox[3] // 2

    # Create a new image with the centered text
    new_img = Image.new('RGB', (img.width, img.height), color='white')
    new_img.paste(cropped_img, (offset_x, offset_y))

    return new_img
    

def preprocess_image(image_path):
  img = delete_box_edge(image_path)

  img_gray = img.convert('L')

  # Threshold the image to create a binary image
  thresh = img_gray.point(lambda x: 1 if x < 128 else 0)

  # Find the bounding box of the text
  bbox = thresh.getbbox()

  # Crop the image to the bounding box
  cropped_img = img.crop(bbox)

  # Create a new image with a border of x white pixels around the cropped image
  border_size = 10
  new_width = cropped_img.width + 2 * border_size
  new_height = cropped_img.height + 2 * border_size
  new_img = Image.new('RGB', (new_width, new_height), color='white')

  # Paste the cropped image onto the new image with a border
  new_img.paste(cropped_img, (border_size, border_size))

  return new_img


def split_csv_to_batches(csv_file, batch_size):
      batches = []
      current_batch = []
      with open(csv_file, "r") as file:
          reader = csv.reader(file)
          next(reader)  # Skip the header line
          for row in reader:
              current_batch.append(row[0])  # Assuming one column CSV
              if len(current_batch) >= batch_size:
                  batches.append(current_batch.copy())
                  current_batch.clear()
          if current_batch:
              batches.append(current_batch.copy())
      return batches


def split_list_into_batches(input_list, batch_size):
    return [list(input_list[i:i + batch_size]) for i in range(0, len(input_list), batch_size)]


def substitute_pad_token(tensor):
  """
  change all 1's (default pad token) to -100 to make sure that padding doesn't influence the loss values
  """
  tensor[tensor == 1] = -100
  return tensor


def replicate_tensor(tensor, num_replicas=2):
    return torch.cat([tensor] * num_replicas)


def get_all_states(file_path=ROOT_PATH + "database/uscities.csv"):
    #df = pd.read_csv(file_path)
    global DF
    df = DF
    # Get unique states from the "state_name" column
    all_states = df['state_name'].unique()
    return all_states


def get_all_cities_in_state(state, file_path=ROOT_PATH + "database/uscities.csv"):
  #df = pd.read_csv(file_path)
  global DF
  df = DF
  # Filter cities
  cities = df[df['state_name'] == state]
  cities = cities['city'].unique()
  return cities


def get_all_zips_in_state_city(state, city, file_path=ROOT_PATH + "database/uscities.csv"):
    start = time.time()
    #df = pd.read_csv(file_path)
    global DF
    df = DF
    end = time.time()
    #print("get all zips in state scity: ", end-start)
    # Filter rows based on city and state
    filtered_rows = df[(df['city'] == city) & (df['state_name'] == state)]
    # Check if any rows match the criteria
    if not filtered_rows.empty:
        zips_value = filtered_rows.iloc[0]['zips']
        return zips_value
    else:
        return []


def get_indices_and_values_of_largest_elements(lst, x):
    if x <= 0 or x > len(lst):
        raise ValueError("Invalid value of 'x'")
    indexed_elements = [(value, index) for index, value in enumerate(lst)]
    indexed_elements.sort(reverse=True)
    return_list = indexed_elements[:x]
    return return_list


def find_5_digit_numbers(file_path=ROOT_PATH+"images/zip.png"):
  start = time.time()
  #Load the model if needed
  if not MODEL_LOADED:
    load_model()

  # Load image
  image = Image.open(file_path).convert("RGB")
  pixel_values = processor(images=image, return_tensors="pt").pixel_values

  # Find all tokens used to represent (parts of) numbers
  vocab = processor.tokenizer.get_vocab()

  # Initialize a list to store digit tokens
  digit_tokens = []

  # Iterate through the vocabulary and check if tokens contain only digits
  for token in vocab.keys():
      if token.isdigit():
          digit_tokens.append(token)

  # Print the list of digit tokens
  #print(len(digit_tokens))
  #element_to_search = '000'
  #if element_to_search in digit_tokens:
  #    print(f"{element_to_search} is in the list.")
  #print(digit_tokens)

  # Make the mapping between single token numbers and their token ids
  number_ids_dict = {} # number, id
  id_number_dict = {} # token id, corresponding number
  for number in digit_tokens:
      tokenized = processor.tokenizer.encode(number, add_special_tokens=False)
      if len(tokenized) == 1:
        number_ids_dict[str(number)] = tokenized[0]
        id_number_dict[tokenized[0]] = str(number)

  # Generate the most probable 5 digit numbers using the constrained vocabulary
  top_list = []

  # Create one list (one token)
  zero_input_string = ""
  labels = processor.tokenizer(zero_input_string, return_tensors="pt").input_ids
  # Set torch to no grad to save resources
  with torch.no_grad():
    outputs = model(pixel_values.to(device), labels=labels.to(device))
  id_list = list(id_number_dict.keys())
  x0 = [outputs.logits[0][-2][x].item() for x in id_list]  # 0123456789
  y0 = torch.nn.functional.softmax(torch.tensor(x0), dim=0).tolist()
  values_indices = get_indices_and_values_of_largest_elements(y0, 3)
  one_list = [(item[0], id_number_dict[id_list[item[1]]]) for item in values_indices]

  #print(one_list)

  for item in one_list:
    if (len(item[1])==5) and (len(top_list)<10):
      one_list.remove(item)
      top_list.append(item)


  # Create two_list
  two_list = []
  for element in one_list:
    input_string = element[1]
    original_prob = element[0]
    labels = processor.tokenizer(input_string, return_tensors="pt").input_ids
    # Set torch to no grad to save resources
    with torch.no_grad():
      outputs = model(pixel_values.to(device), labels=labels.to(device))
    # Why does -1 here work better then -2?
    id_list = list(id_number_dict.keys())
    x1 = [outputs.logits[0][-1][x].item() for x in id_list]  # 0123456789
    y1 = torch.nn.functional.softmax(torch.tensor(x1), dim=0).tolist()
    values_indices = get_indices_and_values_of_largest_elements(y1, 3)
    for result in values_indices:
      two_list.append((original_prob*result[0], input_string + id_number_dict[id_list[result[1]]]))
  
  #print(two_list)

  for item in two_list:
    if (len(item[1])==5) and (len(top_list)<10):
      two_list.remove(item)
      top_list.append(item)

  # Create three_list
  three_list = []
  for element in two_list:
    input_string = element[1]
    original_prob = element[0]
    labels = processor.tokenizer(input_string, return_tensors="pt").input_ids
    # Set torch to no grad to save resources
    with torch.no_grad():
      outputs = model(pixel_values.to(device), labels=labels.to(device))
    # Why does -1 here work better then -2?
    id_list = list(id_number_dict.keys())
    x2 = [outputs.logits[0][-1][x].item() for x in id_list]  # 0123456789
    y2 = torch.nn.functional.softmax(torch.tensor(x2), dim=0).tolist()
    values_indices = get_indices_and_values_of_largest_elements(y2, 3)
    for result in values_indices:
      three_list.append((original_prob*result[0], input_string + id_number_dict[id_list[result[1]]]))
    
  #print(three_list)

  for item in three_list:
    if (len(item[1])==5) and (len(top_list)<10):
      three_list.remove(item)
      top_list.append(item)

  end = time.time()
  #print("Find 5 digit numbers: ", end-start)
  return top_list


def find_5_digit_numbers_bad_words(file_path=ROOT_PATH+"images/zip.png"):
  #Load the model if needed
  if not MODEL_LOADED:
    load_model()

  # Load image
  image = Image.open(file_path).convert("RGB")
  pixel_values = processor(images=image, return_tensors="pt").pixel_values

  # Find all tokens used to represent (parts of) numbers
  vocab = processor.tokenizer.get_vocab()

  # Initialize a list to store digit tokens
  digit_tokens = []

  # Iterate through the vocabulary and check if tokens contain only digits
  for token in vocab.keys():
      if token.isdigit():
          digit_tokens.append(token)

  # Note down all ids of number tokens
  number_ids = []
  for number in digit_tokens:
      tokenized = processor.tokenizer.encode(number, add_special_tokens=False)
      if len(tokenized) == 1:
        number_ids.append(tokenized[0])

  # List of all token ids of unwanted (non-number) tokens
  bad_words_ids=[[id] for id in range(processor.tokenizer.vocab_size) if id not in number_ids]
  start = time.time()

  # Beam search
  with torch.no_grad():
    outputs = model.generate(
      pixel_values.to(device),
      num_beams=10,
      num_return_sequences=10,
      max_length=5,  # You can set the maximum length of the generated text
      early_stopping=True,
      bad_words_ids = bad_words_ids,
      return_dict_in_generate=True,
      output_scores=True
      )
  end = time.time()
  #print("Find 5 digit numbers bad words: ", end-start)

  read_numbers = processor.batch_decode(outputs.sequences, skip_special_tokens=True)
  numbers_sequences_scores = outputs.sequences_scores
  numbers_probabilities = torch.nn.functional.softmax(numbers_sequences_scores, dim=0).tolist()
  return_list = []
  for i, number in enumerate(read_numbers):
    if len(number) == 5:
      return_list.append((numbers_probabilities[i], number))
  return return_list


def closest_matching_integer(input_string):
    # Use regular expression to extract digits
    digits = re.findall(r'\d', input_string)

    # Check if any digits were found
    if digits:
        # Join the extracted digits into a single string
        integer_string = ''.join(digits)
        return integer_string
    else:
        # Return an empty string when no digits are found
        return ""


def closest_matching_float(input_string):
    # Replace commas with periods in the input string
    input_string = input_string.replace(",", ".")

    # Use regular expression to remove non-digit characters and multiple decimal points
    result = re.sub(r'[^\d.]', '', input_string)

    # Keep only the leftmost decimal point
    new_result = ""
    for element in result:
        if element == ".":
            if "." not in new_result:
                new_result += element
        else:
            new_result += element

    # Return if string can be converted to a float
    try:
        float(new_result)
        return str(float(new_result))
    except ValueError:
        return ""

    # # Check if any digits or a decimal point were found
    # if new_result:
    #     return str(float(new_result))
    # else:
    #     # Return an empty string when no digits or decimal points are found
    #     return ""


def find_5_digit_numbers_regex(file_path=ROOT_PATH+"images/zip.png"):
    start = time.time()

    #Load the model if needed
    if not MODEL_LOADED:
      load_model()

    # Load image
    image = Image.open(file_path).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values

    start2 = time.time()
    # Beam search
    with torch.no_grad():
      outputs = model.generate(
        pixel_values.to(device),
        num_beams=3,
        num_return_sequences=3,
        max_length=7,  # You can set the maximum length of the generated text
        early_stopping=True,
        return_dict_in_generate=True,
        output_scores=True
        )
    end2 = time.time()
    #print("Time beam search numbers: ", end2-start2)

    read_numbers = processor.batch_decode(outputs.sequences, skip_special_tokens=True)
    read_numbers = [closest_matching_integer(number) for number in read_numbers]
    numbers_sequences_scores = outputs.sequences_scores
    numbers_probabilities = torch.nn.functional.softmax(numbers_sequences_scores, dim=0).tolist()
    return_list = []
    for i, number in enumerate(read_numbers):
      if len(number) == 5:
        return_list.append((numbers_probabilities[i], number))
    end = time.time()
    #print("Teime regex: ", end-start)
    return return_list


def read_number_regex(file_path, k=3, use_image_uncertainty=False):
    #Load the model if needed
    if not MODEL_LOADED:
      load_model()

    # Load image
    image = preprocess_image(file_path)
    pixel_values = processor(images=image, return_tensors="pt").pixel_values

    # Beam search
    with torch.no_grad():
      outputs = model.generate(
        pixel_values.to(device),
        num_beams=k,
        num_return_sequences=k,
        max_length=10,  # You can set the maximum length of the generated text
        early_stopping=True,
        return_dict_in_generate=True,
        output_scores=True
        )
    
    read_numbers = processor.batch_decode(outputs.sequences, skip_special_tokens=True)
    #print(read_numbers)
    read_numbers = [closest_matching_float(number) for number in read_numbers]
    #print(read_numbers)
    numbers_sequences_scores = outputs.sequences_scores
    #print("first sequence score: ", numbers_sequences_scores )
    image_certainty = torch.sigmoid(9 * (numbers_sequences_scores[0] + 0.7)).item()
    #print("img certaintly: ", image_certainty)
    numbers_probabilities = torch.nn.functional.softmax(numbers_sequences_scores, dim=0).tolist()
    return_list = []
    for i, number in enumerate(read_numbers):
      if len(number) > 0:
        # Optional to multiply each probability with image_certainty
        if use_image_uncertainty:
          return_list.append([number, image_certainty*numbers_probabilities[i]])
        else:
          return_list.append([number, numbers_probabilities[i]])
    return return_list


def read_number_bad_words(file_path, k=3):
    #Load the model if needed
    if not MODEL_LOADED:
      load_model()

    # Load image
    image = Image.open(file_path).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values

    # Find all tokens used to represent (parts of) numbers
    vocab = processor.tokenizer.get_vocab()

    # Initialize a list to store digit tokens
    digit_tokens = []

    # Iterate through the vocabulary and check if tokens contain only digits
    for token in vocab.keys():
        if token.isdigit():
            digit_tokens.append(token)

    # Note down all ids of number tokens
    number_ids = []
    for number in digit_tokens:
        tokenized = processor.tokenizer.encode(number, add_special_tokens=False)
        if len(tokenized) == 1:
          number_ids.append(tokenized[0])

    # List of all token ids of unwanted (non-number) tokens
    bad_words_ids=[[id] for id in range(processor.tokenizer.vocab_size) if id not in number_ids]

    # Beam search
    with torch.no_grad():
      outputs = model.generate(
        pixel_values.to(device),
        num_beams=k,
        num_return_sequences=k,
        max_length=10,  # You can set the maximum length of the generated text
        early_stopping=True,
        bad_words_ids = bad_words_ids,
        return_dict_in_generate=True,
        output_scores=True
        )
    
    read_numbers = processor.batch_decode(outputs.sequences, skip_special_tokens=True)
    #print(read_numbers)
    numbers_sequences_scores = outputs.sequences_scores
    print("first sequence score: ", numbers_sequences_scores )
    numbers_probabilities = torch.nn.functional.softmax(numbers_sequences_scores, dim=0).tolist()
    return_list = []
    for i, number in enumerate(read_numbers):
      if len(number) > 0:
        return_list.append([number, numbers_probabilities[i]])
    return return_list


def get_city_state_for_zip(zip_code, file_path=ROOT_PATH + "database/uscities.csv"):
    #df = pd.read_csv(file_path)
    global DF
    df = DF
    # Filter rows based on valid zip codes and non-null zips
    valid_rows = df[(df['zips'].notnull()) & (df['zips'].str.contains(zip_code, na=False))]
    # Check if any rows match the criteria
    if not valid_rows.empty:
        city = valid_rows.iloc[0]['city']
        state = valid_rows.iloc[0]['state_name']
        return city, state
    else:
        return None, None


def threshold_checkbox(image_path, checkbox_number):
    image = Image.open(image_path)
    # Convert the image to grayscale
    image_gray = image.convert('L')
    # Convert PIL image to NumPy array
    image_np = np.array(image_gray)
    hist, bins = np.histogram(image_np.flatten(), bins=256, range=[0, 256])
    black_pixels = hist[0]
    white_pixels = hist[255]

    # print(black_pixels)
    # print(white_pixels)
    # print("---------------")

    lower_transition = 320
    upper_transition = 200
    lower = 400
    upper = 1100
    if checkbox_number == 1:
      default_white = 1203
    else:
      default_white = 529

    if (lower < black_pixels) and (black_pixels < upper):
      return 0.95

    elif (lower-lower_transition < black_pixels) and (black_pixels < lower):
      return_prob = ((black_pixels-(lower-lower_transition)) / lower_transition)**2
      # special case where there is only a small bit of black in box
      white_bonus = ((default_white - white_pixels) / black_pixels) * 0.7
      # print(white_bonus)
      return_prob += white_bonus
      if return_prob >= 1. :
        return 0.95
      else:
        return return_prob

    elif (upper < black_pixels) and (black_pixels < upper+upper_transition):
      return 0.95 - ((black_pixels-upper) / upper_transition)

    else:
      return 0.01




########## ProbLog predicates ##########
@problog_export('+term', '-term')
def string_to_symbol(arg1):
    return str(arg1)[1:-1].lower()




@problog_export('+term', '-float')
def string_to_float(arg1):
    return float(str(arg1)[1:-1].lower())




@problog_export('+term', '-term')
def variable_to_string(arg1):
    return "'"+str(arg1)[1:-1]+"'"




@problog_export( '-list')
def all_states_nn():
    # Load the model if needed
    if not MODEL_LOADED:
      load_model()

    # Import image
    image = Image.open(ROOT_PATH + "images/state.png").convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values

    # Get all states in batches
    states = get_all_states()
    states = [string.lower() for string in states]
    batches = split_list_into_batches(states, batch_size=32)
    print(batches)

    # Compute the loss for the image and each target string
    loss_list = []
    for batch in batches:
      labels = processor.tokenizer(batch, padding=True, return_tensors="pt").input_ids
      labels = substitute_pad_token(labels).to(device)
      # Set torch to no grad to save resources
      with torch.no_grad():
        outputs = model(replicate_tensor(pixel_values, len(batch)).to(device), labels=labels)
      logits = outputs.logits
      #batch_losses = [torch.mean(torch.nn.functional.cross_entropy(logits[i], labels[i], reduction='none')[1:3]) for i in range(0, len(batch))]
      batch_losses = [torch.nn.functional.cross_entropy(logits[i], labels[i], reduction='mean') for i in range(0, len(batch))]
      loss_list += batch_losses

    print(loss_list)

    # Take softmax (after negation)
    probabilities_tensor = torch.nn.functional.softmax(-1 * torch.tensor(loss_list) / 1.5, dim=0) # higher temperature (1.5)

    # Make list with (string, probability) pairs
    return_list = []
    for i, state in enumerate(states):
      return_list.append([state, probabilities_tensor[i].item()])
    #print(return_list)
    return return_list




@problog_export( '-list')
def all_states():
    # Load the model if needed
    if not MODEL_LOADED:
      load_model()

    start4 = time.time()

    # Import image
    image = Image.open(ROOT_PATH + "images/state.png").convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values

    # Get all states
    states = get_all_states()

    # Read the word written in the state box
    # outputs = model.generate(
    #     pixel_values.to(device),
    #     max_length=20,  # You can set the maximum length of the generated text
    #     #early_stopping=True,
    #   )
    with torch.no_grad():
      outputs = model.generate(pixel_values.to(device))
    read = processor.batch_decode(outputs, skip_special_tokens=True)[0]
    #print(read)
    #print(states)

    # Compute the levenshtein distance from read for each state
    #start = time.time()
    levenshtein_distances = [Levenshtein.distance(read, state, weights=(1, 2, 2)) for state in states]
    #print(levenshtein_distances)
    #end = time.time()
    #print("Time spent computing levenshtein state: ", end-start)

    # Take softmax (after negation)
    probabilities_tensor = torch.nn.functional.softmax(-1 * torch.tensor(levenshtein_distances) / 0.8, dim=0) # lower temperature (0.8)

    # Make list with (string, probability) pairs
    return_list = []
    for i, state in enumerate(states):
      return_list.append([str(state), probabilities_tensor[i].item()])
    top_5 = sorted(return_list, key=lambda x: x[1], reverse=True)[0:5]
    #print(top_5)
    end4 = time.time()
    #print("Time spent computing all_states: ", end4-start4)
    return top_5




@problog_export('+str', '-list')
def all_cities_given_state_nn(state):
    # Load the model if needed
    if not MODEL_LOADED:
      load_model()

    # Import image
    image = Image.open(ROOT_PATH + "images/city2.png").convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values

    # Get all cities in batches
    state = str(state)[1:-1]
    cities = get_all_cities_in_state(state)
    #states = [string.lower() for string in states]
    batches = split_list_into_batches(cities, batch_size=32)
    print(state)
    print(batches)

    # Compute the loss for the image and each target string
    loss_list = []
    for batch in batches:
      labels = processor.tokenizer(batch, padding=True, return_tensors="pt").input_ids
      labels = substitute_pad_token(labels).to(device)
      # Set torch to no grad to save resources
      with torch.no_grad():
        outputs = model(replicate_tensor(pixel_values, len(batch)).to(device), labels=labels)
      logits = outputs.logits
      #batch_losses = [torch.mean(torch.nn.functional.cross_entropy(logits[i], labels[i], reduction='none')[1:3]) for i in range(0, len(batch))]
      batch_losses = [torch.nn.functional.cross_entropy(logits[i], labels[i], reduction='mean') for i in range(0, len(batch))]
      loss_list += batch_losses

    print(loss_list)

    # Take softmax (after negation)
    probabilities_tensor = torch.nn.functional.softmax(-1 * torch.tensor(loss_list) / 0.5, dim=0)

    # Make list with (string, probability) pairs
    return_list = []
    for i, state in enumerate(cities):
      return_list.append([state, probabilities_tensor[i].item()])
    print(return_list)
    top_5 = sorted(return_list, key=lambda x: x[1], reverse=True)[0:5]
    return top_5




@problog_export('+str', '-list')
def all_cities_given_state(state):
    start = time.time()

    global CITY_READ
    if CITY_READ is None:
      # Load the model if needed
      if not MODEL_LOADED:
        load_model()

      # Import image
      image = Image.open(ROOT_PATH + "images/city.png").convert("RGB")
      pixel_values = processor(images=image, return_tensors="pt").pixel_values

      # Read the word written in the city box
      outputs = model.generate(
        pixel_values.to(device),
        max_length=20,  # You can set the maximum length of the generated text
        #early_stopping=True,
      )
      read = processor.batch_decode(outputs, skip_special_tokens=True)[0]
      CITY_READ = read
    else:
      read = CITY_READ

    # Get all cities
    state = str(state)[1:-1]
    cities = get_all_cities_in_state(state)
    #print(batches)

    # Compute the levenshtein distance from read for each state
    #start2 = time.time()
    levenshtein_distances = [Levenshtein.distance(read, city) for city in cities]
    #end2 = time.time()
    #print("Time spent computing levenshtein city : ", end2-start2)

    # Take softmax (after negation)
    probabilities_tensor = torch.nn.functional.softmax(-1 * torch.tensor(levenshtein_distances) / 0.5, dim=0) # lower temperature (0.5)

    # Make list with (string, probability) pairs
    return_list = []
    for i, city in enumerate(cities):
      return_list.append([city, probabilities_tensor[i].item()])
    top_5 = sorted(return_list, key=lambda x: x[1], reverse=True)[0:5]

    end = time.time()
    #print("Time spent on all_cities_given_state: ", end-start)
    return top_5




@problog_export('+str', '+str', '-list')
def all_zips_given_state_city(state, city):
    start3 = time.time()

    global ZIP_READ
    if ZIP_READ is None:
      # Load the model if needed
      if not MODEL_LOADED:
        load_model()

      # Import image
      image = Image.open(ROOT_PATH + "images/zip.png").convert("RGB")
      pixel_values = processor(images=image, return_tensors="pt").pixel_values

      # Read the word written in the city box
      outputs = model.generate(
        pixel_values.to(device),
        max_length=20,  # You can set the maximum length of the generated text
        #early_stopping=True,
      )
      read = processor.batch_decode(outputs, skip_special_tokens=True)[0]
      ZIP_READ = read
    else:
      read = ZIP_READ

    # Get all zips
    state = str(state)[1:-1]
    city = str(city)[1:-1]
    zips = get_all_zips_in_state_city(state, city)
    zips = zips.split()
    #print(zips)

    # Compute the levenshtein distance from read for each state
    #start2 = time.time()
    levenshtein_distances = [Levenshtein.distance(read, item) for item in zips]
    #end2 = time.time()
    #print("Time spent computing levenshtein zip  : ", end2-start2)

    # Take softmax (after negation)
    probabilities_tensor = torch.nn.functional.softmax(-1 * torch.tensor(levenshtein_distances) / 0.5, dim=0) # lower temperature (0.5)

    # Make list with (string, probability) pairs
    return_list = []
    for i, item in enumerate(zips):
      return_list.append([item, probabilities_tensor[i].item()])
    top_5 = sorted(return_list, key=lambda x: x[1], reverse=True)[0:5]

    end3 = time.time()
    #print("Time spent on all_zips_given_state_city: ", end3-start3)
    return top_5




@problog_export( '-list')
def all_from_zip():
    start = time.time()
    # Get the possible 5 digit numbers and their probabilities
    # possible_zips = find_5_digit_numbers_bad_words()
    # possible_zips = find_5_digit_numbers()
    possible_zips = find_5_digit_numbers_regex()


    # Make sure that there are no duplicates
    duplicate_free_possible_zips = []
    for i, item in enumerate(possible_zips):
      for other_item in possible_zips[i+1:]:
        if item[1] == other_item[1]:
          #print(item)
          new_prob = item[0] + other_item[0]
          possible_zips.remove(other_item)
          item = (new_prob, item[1])
      duplicate_free_possible_zips.append(item)

    # Make result list
    result_list = []
    for possible_zip in duplicate_free_possible_zips:
      number = possible_zip[1]
      prob = possible_zip[0]
      city, state = get_city_state_for_zip(number)
      if city is not None:
        result_list.append([state, city, number, prob])
    
    end = time.time()
    #print("Time spent on all_from_zip: ", end-start)
    return result_list




@problog_export('+term', '-float')
def checkbox_probability(arg1):
    status = str(arg1)
    if status == "single":
      image_path = ROOT_PATH + "images/checkbox1.png"
      checkbox_number = 1
    elif status == "jointly":
      image_path = ROOT_PATH + "images/checkbox2.png"
      checkbox_number = 2
    elif status == "mfs":
      image_path = ROOT_PATH + "images/checkbox3.png"
      checkbox_number = 3
    elif status == "hoh":
      image_path = ROOT_PATH + "images/checkbox4.png"
      checkbox_number = 4
    elif status == "qss":
      image_path = ROOT_PATH + "images/checkbox5.png"
      checkbox_number = 5
    elif status == "spouse_donation":
      image_path = ROOT_PATH + "images/checkbox6.png"
      checkbox_number = 6
    return threshold_checkbox(image_path, checkbox_number)




@problog_export('-float')
def spouse_or_child_name_probability():
    start = time.time()
    image_path = ROOT_PATH + "images/spouse_or_child_name.png"
    
     # Load the model if needed
    if not MODEL_LOADED:
      load_model()

    # Import image
    image = Image.open(image_path).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values

    # Beam search
    outputs = model.generate(
    pixel_values.to(device),
    num_beams=4,
    num_return_sequences=4,
    max_length=20,  # You can set the maximum length of the generated text
    early_stopping=True,
    return_dict_in_generate=True,
    output_scores=True
    )

    best_sequence_score = outputs.sequences_scores[0]
    probability = torch.sigmoid(9 * (best_sequence_score + 0.7))
    #print("----------")
    #print(best_sequence_score)
    #print(probability)
    #print("----------")
    end = time.time()
    #print("Time spent on spouse_or_child_name_probability: ", end-start)

    return probability.item()




@problog_export('-float')
def spouse_name_probability():
    start = time.time()
    # Merge the two parts of the spouse_name image together
    image1 = Image.open(ROOT_PATH+'images/spouse_name_1.png')
    image2 = Image.open(ROOT_PATH+'images/spouse_name_2.png')
    image1_size = image1.size
    image2_size = image2.size
    new_image = Image.new('RGB',(2*image1_size[0], image1_size[1]), (0,0,0))
    new_image.paste(image1,(0,0))
    new_image.paste(image2,(image1_size[0],0))
    new_image.save(ROOT_PATH+'images/spouse_name.png',"PNG")
    image_path = ROOT_PATH + "images/spouse_name.png"
    
     # Load the model if needed
    if not MODEL_LOADED:
      load_model()

    # Import image
    image = Image.open(image_path).convert("RGB")
    pixel_values = processor(images=image, return_tensors="pt").pixel_values

    # Beam search
    outputs = model.generate(
    pixel_values.to(device),
    num_beams=4,
    num_return_sequences=4,
    max_length=20,  # You can set the maximum length of the generated text
    early_stopping=True,
    return_dict_in_generate=True,
    output_scores=True
    )

    best_sequence_score = outputs.sequences_scores[0]
    probability = torch.sigmoid(9 * (best_sequence_score + 0.7))
    #print("----------")
    #print(best_sequence_score)
    #print(probability)
    #print("----------")
    end = time.time()
    #print("Time spent on spouse_name_probability: ", end-start)

    return probability.item()




@problog_export('+str', '-list')
def read_number(box_name):
    start = time.time()
    box_name = str(box_name)[1:-1]
    # allowed_names = ["box_16", "box_17", "box_18", "box_19", "box_20", "box_21", "box_22", "box_23"]
    # if box_name not in allowed_names:
    #   return []
    file_path = ROOT_PATH+"images/"+box_name+".png"
    #print("bad words: ", read_number_bad_words(file_path, k=3))
    #print("regex: ", read_number_regex(file_path, k=3))

    possible_numbers = read_number_regex(file_path, k=3, use_image_uncertainty=True)
    #possible_numbers = read_number_bad_words(file_path, k=3)

    # Make sure that there are no duplicates
    duplicate_free_possible_numbers = []
    for i, item in enumerate(possible_numbers):
      for other_item in possible_numbers[i+1:]:
        if item[0] == other_item[0]:
          #print(item)
          new_prob = min(0.99, item[1] + other_item[1]) #* 0.9
          possible_numbers.remove(other_item)
          item = [item[0], new_prob]
      duplicate_free_possible_numbers.append(item)
    total_prob = 0
    for i, item in enumerate(duplicate_free_possible_numbers):
      # Also tone down the given probs
      item[1] = item[1] * 0.9
      total_prob += item[1]
    duplicate_free_possible_numbers = [['-1.0', float(1-total_prob)]] + duplicate_free_possible_numbers
    
    print("possible numers in ", box_name, " : ", duplicate_free_possible_numbers)

    end = time.time()
    #print("Time spent on read_number: ", end-start)

    return duplicate_free_possible_numbers
    #return read_number_bad_words(file_path, k=3)




########## ProbLog predicates ##########
def read_number_top_k(box_name, k):
    start = time.time()
    box_name = str(box_name)[1:-1]
    # allowed_names = ["box_16", "box_17", "box_18", "box_19", "box_20", "box_21", "box_22", "box_23"]
    # if box_name not in allowed_names:
    #   return []
    file_path = ROOT_PATH+"images/"+box_name+".png"
    #print("bad words: ", read_number_bad_words(file_path, k=3))
    #print("regex: ", read_number_regex(file_path, k=3))

    possible_numbers = read_number_regex(file_path, k=k, use_image_uncertainty=True)
    #possible_numbers = read_number_bad_words(file_path, k=3)

    # Make sure that there are no duplicates
    duplicate_free_possible_numbers = []
    for i, item in enumerate(possible_numbers):
      for other_item in possible_numbers[i+1:]:
        if item[0] == other_item[0]:
          #print(item)
          new_prob = min(0.99, item[1] + other_item[1]) #* 0.9
          possible_numbers.remove(other_item)
          item = [item[0], new_prob]
      duplicate_free_possible_numbers.append(item)
    total_prob = 0
    for i, item in enumerate(duplicate_free_possible_numbers):
      # Also tone down the given probs
      item[1] = item[1] * 0.9
      total_prob += item[1]
    duplicate_free_possible_numbers = [['-1.0', float(1-total_prob)]] + duplicate_free_possible_numbers
    
    print("possible numers in ", box_name, " : ", duplicate_free_possible_numbers)

    end = time.time()
    #print("Time spent on read_number: ", end-start)

    return duplicate_free_possible_numbers
    #return read_number_bad_words(file_path, k=3)


def read_reset():
  global CITY_READ
  global ZIP_READ
  CITY_READ = None
  ZIP_READ = None


