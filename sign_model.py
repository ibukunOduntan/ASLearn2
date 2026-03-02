import cv2
import numpy as np
import math
import time
from random import random
# NOTE: Removed 'from cvzone.HandTrackingModule import HandDetector' as detector is passed in
# NOTE: Removed 'from english_words import english_words_lower_alpha_set' as it's unused

words = [i for i in sorted(['utensil','love','behave','pride','confident', 'peace', 'garden', 'child']) if ('z' not in i and 'j' not in i) and len(i) > 3 and len(i) <= 10]
start_time = time.time()
curr_time = 0
easy_word_user = ''
easy_word = words[int(random()*len(words))].upper()
easy_word_index = 0

#Main function

offset = 20
imgSize = 300
score = 0

def getLetter(result):
    classLabels ={
        0: 'A', 1: 'B', 2: 'C', 3: 'D', 4: 'E', 5: 'F', 6: 'G', 7: 'H', 8: 'I',
        9: 'K', 10: 'L', 11: 'M', 12: 'N', 13: 'O', 14: 'P', 15: 'Q', 16: 'R',
        17: 'S', 18: 'T', 19: 'U', 20: 'V', 21: 'W', 22: 'X', 23: 'Y',
    }
    try:
        res = int(result)
        return classLabels[res]
    except:
        return "error"
        

def easy_mode(width, height, img, classifier, detector):
    global easy_word_user, easy_word, easy_word_index, curr_time, score

    # CRITICAL FIX: The detector is now passed in and NOT re-initialized.
    # detector = HandDetector(maxHands=1) # <- Removed this line!
    
    # EFFICENCY IMPROVEMENT: Loading the helper image on every frame is wasteful.
    # It should be loaded globally in app.py and passed in, but for now we'll load it here, 
    # though it is still inefficient. (See "Next Steps" below)
    try:
        letter_help = cv2.resize(cv2.imread('C:/Users/ibuku/Downloads/MYSIGNLANGAPPWORK/SignLangApp-main/static/easy_mode_letters/{}.png'.format(easy_word[easy_word_index].lower())), (0,0), fx=0.2, fy=0.2)
    except:
        letter_help = np.zeros((50, 50, 3), dtype=np.uint8) # Fallback if image path is bad

    imgOutput = img.copy()
    
    # Text drawing logic (CPU intensive but necessary for UI)
    try:
        cv2.putText(imgOutput, easy_word, (int(width*0.05), int(height*0.95)), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2, cv2.LINE_4)
        cv2.putText(imgOutput, easy_word_user, (int(width*0.05), int(height*0.95)), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 2, cv2.LINE_4)
        cv2.putText(imgOutput, "User score: " + str(score), (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

    except Exception as e:
        print(f"Error drawing text: {e}")
        
    # Hand detection is performed on the original image 'img'
    hands, img = detector.findHands(img, draw = True)
    
    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        # Cropping and padding logic (Creates new Numpy arrays/memory)
        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
        imgCrop = img[y - offset:y + h + offset, x - offset:x + w + offset]

        # Check for empty crop (happens if hand is at the edge)
        if imgCrop.size == 0:
            print("Warning: Empty crop area.")
            return imgOutput, score # Return current frame

        aspectRatio = h / w
        
        # Resizing and classification (Major CPU/Memory operations)
        if aspectRatio > 1:
            k = imgSize / h
            wCalc = math.ceil(k * w)
            imgResize = cv2.resize(imgCrop, (wCalc, imgSize))
            wGap = math.ceil((imgSize - wCalc) / 2)
            imgWhite[:, wGap:wCalc + wGap] = imgResize
        else:
            k = imgSize / w
            hCalc = math.ceil(k * h)
            imgResize = cv2.resize(imgCrop, (imgSize, hCalc))
            hGap = math.ceil((imgSize - hCalc) / 2)
            imgWhite[hGap:hCalc + hGap, :] = imgResize
        
        # Call the classifier only once per frame where detection is successful
        prediction, index = classifier.getPrediction(imgWhite, draw = True)
            
        # Time-gating the prediction result to avoid rapid, noisy classification
        if curr_time < round((time.time() - start_time)/3,1):
                curr_time = round((time.time() - start_time)/3,1)
                try:
                    max_index = np.argmax(prediction)
                    max_value = prediction[max_index]
                    print("Predicted:",getLetter(str(max_index)), ", pred prob:", max_value, ", current index:", easy_word_index, ", current time:", curr_time)
                    
                    pred_letter = getLetter(str(max_index))
                    # Simplified logic check:
                    is_correct_letter = easy_word_index < len(easy_word) and pred_letter == easy_word[easy_word_index]

                    if max_value >= 0.8 and is_correct_letter:
                        # Check for repeated letter logic (A, A, B) vs (A, B)
                        if easy_word_index == 0 or pred_letter != easy_word[easy_word_index - 1] or (easy_word_index > 0 and pred_letter == easy_word[easy_word_index - 1]):
                            easy_word_user += pred_letter
                            easy_word_index += 1

                    if easy_word_user == easy_word:
                        time.sleep(0.5) # Pausing the thread will severely drop FPS
                        score += 1
                        easy_word = words[int(random()*len(words))].upper()
                        easy_word_index = 0
                        easy_word_user = ''

                except Exception as e:
                    print(f"Error in prediction logic: {e}")
                    
    # Overlay the helper image
    if letter_help.size > 0 and width > letter_help.shape[1] + 5 and height > letter_help.shape[0] + 5:
        imgOutput[5:5+letter_help.shape[0],width-5-letter_help.shape[1]:width-5] = letter_help
    else:
        # Draw a simple text fallback if the image couldn't be loaded or path is wrong
        cv2.putText(imgOutput, "No Helper Image", (width - 150, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)

    return imgOutput, score
    
        
def hard_mode(width, height, img, classifier, detector):
    # This mode re-uses the same global state variables, which might be confusing,
    # but we'll focus on efficiency.
    global easy_word_user, easy_word, easy_word_index, curr_time, score

    # CRITICAL FIX: The detector is now passed in and NOT re-initialized.
    # detector = HandDetector(maxHands=1) # <- Removed this line!
    
    imgOutput = img.copy()
    # ... (rest of the drawing and processing logic remains the same) ...

    try:
        cv2.putText(imgOutput, easy_word, (int(width*0.05), int(height*0.95)), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 2, cv2.LINE_4)
        cv2.putText(imgOutput, easy_word_user, (int(width*0.05), int(height*0.95)), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 2, cv2.LINE_4)
        cv2.putText(imgOutput, "User score: " + str(score), (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2, cv2.LINE_AA)

    except Exception as e:
        print(e)
        
    hands, img = detector.findHands(img, draw = True)
    if hands:
        hand = hands[0]
        x, y, w, h = hand['bbox']

        imgWhite = np.ones((imgSize, imgSize, 3), np.uint8) * 255
        imgCrop = img[y - offset:y + h + offset, x - offset:x + w + offset]
        
        if imgCrop.size == 0:
            print("Warning: Empty crop area.")
            return imgOutput, score # Return current frame

        aspectRatio = h / w
        if aspectRatio > 1:
            k = imgSize / h
            wCalc = math.ceil(k * w)
            
            imgResize = cv2.resize(imgCrop, (wCalc, imgSize))
            wGap = math.ceil((imgSize - wCalc) / 2)
    
            imgWhite[:, wGap:wCalc + wGap] = imgResize
            prediction, index = classifier.getPrediction(imgWhite, draw = True)
        else:
            k = imgSize / w
            hCalc = math.ceil(k * h)
            imgResize = cv2.resize(imgCrop, (imgSize, hCalc))
            hGap = math.ceil((imgSize - hCalc) / 2)
            imgWhite[hGap:hCalc + hGap, :] = imgResize
            prediction, index = classifier.getPrediction(imgWhite, draw = True)
            
        if curr_time < round((time.time() - start_time)/3,1):
                curr_time = round((time.time() - start_time)/3,1)
                try:
                    max_index = np.argmax(prediction)
                    max_value = prediction[max_index]
                    print("Predicted:",getLetter(str(max_index)), ", pred prob:", max_value, ", current index:", easy_word_index, ", current time:", curr_time)
                    
                    pred_letter = getLetter(str(max_index))
                    is_correct_letter = easy_word_index < len(easy_word) and pred_letter == easy_word[easy_word_index]

                    if max_value >= 0.8 and is_correct_letter:
                        if easy_word_index == 0 or pred_letter != easy_word[easy_word_index - 1] or (easy_word_index > 0 and pred_letter == easy_word[easy_word_index - 1]):
                            easy_word_user += pred_letter
                            easy_word_index += 1

                    if easy_word_user == easy_word:
                        time.sleep(0.5)
                        score += 1
                        easy_word = words[int(random()*len(words))].upper()
                        easy_word_index = 0
                        easy_word_user = ''

                except Exception as e:
                    print(e)
    # The original hard_mode commented out the helper image, so we'll leave it out.
    # imgOutput[5:5+letter_help.shape[0],width-5-letter_help.shape[1]:width-5] = letter_help

    return imgOutput, score