import cv2
import mediapipe as mp
import csv
import copy
import itertools
import string
import math
import numpy as np
import pandas as pd

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands

# Variable to track the previous detected gesture
previous_gesture = None

def get_rule_based_sign(landmark_list, history):
    """
    This is the FINAL manager function. It checks for all known rule-based signs
    in a specific order of priority to prevent overlaps and ensure accuracy.
    """
    # Priority 1: Dynamic Signs (must be checked first)
    if detect_sign_J(landmark_list, history):
        return 'J'
        
    # Priority 2: Very unique static signs (unlikely to be confused)
    if detect_sign_L(landmark_list):
        return 'L'
    if detect_sign_Y(landmark_list):
        return 'Y'
    if detect_sign_I(landmark_list):
        return 'I'
    if detect_sign_X(landmark_list):
        return 'X'
        
    # Priority 3: Orientation-dependent signs (up vs. down)
    if detect_sign_K(landmark_list): # Check for upward 'K'
        return 'K'
    if detect_sign_H(landmark_list): # Sideways two fingers
        return 'H'
    if detect_sign_G(landmark_list): # Sideways one finger + thumb
        return 'G'
        
    # Priority 4: Two-finger signs (U vs. V)
    if detect_sign_U(landmark_list): # Fingers together
        return 'U'
    if detect_sign_V(landmark_list): # Fingers apart
        return 'V'

    # Priority 5: Fist-based signs (Order is CRITICAL here)
    if detect_sign_A(landmark_list): # Thumb on side
        return 'A'
    if detect_sign_E(landmark_list): # Fingers over thumb
        return 'E'
    if detect_sign_S(landmark_list): # Thumb in front
        return 'S'

    # Priority 6: Open hand signs
    if detect_sign_B(landmark_list): # Flat hand
        return 'B'
    if detect_sign_C(landmark_list): # Curved hand
        return 'C'
        
    # Priority 7: Unique single-finger signs
    if detect_sign_D(landmark_list):
        return 'D'
    if detect_sign_Z(landmark_list): # Static '1'/'Z' pose
        return 'Z'
        
    # Priority 8: Numbers (checked last to prioritize letters)
    if detect_sign_0(landmark_list):
        return '0'
    if detect_sign_1(landmark_list):
        return '1'
    if detect_sign_2(landmark_list):
        return '2'
    if detect_sign_3(landmark_list):
        return '3'
    if detect_sign_4(landmark_list):
        return '4'
    if detect_sign_5(landmark_list):
        return '5'
    if detect_sign_6(landmark_list):
        return '6'
    if detect_sign_7(landmark_list):
        return '7'
    if detect_sign_8(landmark_list):
        return '8'
    if detect_sign_9(landmark_list):
        return '9'

    # If no rule matched after checking all of them
    return None

def detect_sign_0(landmark_list, debug=False):
    """
    Detects the sign for the number '0'.
    - All fingertips must form a very tight cluster, same as the letter 'O'.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # Check that all fingertips are clustered together tightly.
    is_O_shape = False
    finger_tips = [landmark_list[i] for i in [4, 8, 12, 16, 20]]
    
    max_dist = 0
    for i in range(len(finger_tips)):
        for j in range(i + 1, len(finger_tips)):
            dist = _distance(finger_tips[i], finger_tips[j])
            if dist > max_dist:
                max_dist = dist
                
    palm_width = _distance(landmark_list[5], landmark_list[17])
    
    # The cluster of tips must be smaller than 30% of the palm's width.
    if palm_width > 0 and (max_dist / palm_width) < 0.3:
        is_O_shape = True

    if is_O_shape:
        return True

    return False

def detect_sign_1(landmark_list, debug=False):
    """
    Detects the sign for the number '1'.
    - The Index finger is straight up.
    - The other fingers are folded into a fist.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the Index finger is straight.
    index_is_straight = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160

    # 2. Check if the Middle, Ring, and Pinky fingers are folded.
    fingers_folded = 0
    if _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 100:
        fingers_folded += 1
    if _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100:
        fingers_folded += 1
    if _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 100:
        fingers_folded += 1

    # 3. EXCLUSION RULE: Make sure it's not sign 'D'.
    not_D_sign = True
    circle_fingers_tips = [landmark_list[4], landmark_list[12], landmark_list[16]]
    max_dist = 0
    for i in range(len(circle_fingers_tips)):
        for j in range(i + 1, len(circle_fingers_tips)):
            dist = _distance(circle_fingers_tips[i], circle_fingers_tips[j])
            if dist > max_dist:
                max_dist = dist
    palm_width = _distance(landmark_list[5], landmark_list[17])
    if palm_width > 0 and (max_dist / palm_width) < 0.5:
        not_D_sign = False

    if index_is_straight and fingers_folded >= 2 and not_D_sign:
        return True

    return False

def detect_sign_2(landmark_list, debug=False):
    """
    Detects the sign for the number '2'.
    - Index and Middle fingers are straight up and spread apart.
    - Excludes 'K' by checking the thumb position.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if Index and Middle fingers are straight.
    index_is_straight = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160
    middle_is_straight = _angle(landmark_list[9], landmark_list[10], landmark_list[12]) > 160
 
    # 2. Check if Ring and Pinky fingers are folded.
    ring_is_folded = _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100
    pinky_is_folded = _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 100
 
    # 3. CRITICAL CHECK: The tips of the Index and Middle fingers must be APART.
    tips_are_apart = False
    dist_tips = _distance(landmark_list[8], landmark_list[12])
    palm_width = _distance(landmark_list[5], landmark_list[17])
    
    if palm_width > 0 and (dist_tips / palm_width) > 0.3:
        tips_are_apart = True
        
    # 4. EXCLUSION RULE: Check that the thumb is NOT between the fingers (to exclude 'K').
    thumb_not_between = True
    thumb_tip = landmark_list[4]
    index_base = landmark_list[5]
    middle_base = landmark_list[9]
    if index_base[0] < thumb_tip[0] < middle_base[0] or \
       middle_base[0] < thumb_tip[0] < index_base[0]:
        thumb_not_between = False
 
    if index_is_straight and middle_is_straight and ring_is_folded and pinky_is_folded and tips_are_apart and thumb_not_between:
        return True

    return False

def detect_sign_3(landmark_list, debug=False):
    """
    Detects the sign for the number '3'.
    - The Thumb, Index, and Middle fingers are straight up.
    - The Ring and Pinky fingers are folded.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if Thumb, Index, and Middle fingers are straight.
    thumb_is_straight = _angle(landmark_list[1], landmark_list[2], landmark_list[4]) > 150
    index_is_straight = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160
    middle_is_straight = _angle(landmark_list[9], landmark_list[10], landmark_list[12]) > 160

    # 2. Check if the Ring and Pinky fingers are folded.
    ring_is_folded = _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100
    pinky_is_folded = _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 100

    # If all conditions are met, it's '3'.
    if thumb_is_straight and index_is_straight and middle_is_straight and ring_is_folded and pinky_is_folded:
        return True

    return False

def detect_sign_4(landmark_list, debug=False):
    """
    Detects the sign for the number '4'.
    - The four main fingers (Index, Middle, Ring, Pinky) are straight up.
    - The thumb is folded into the palm.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the four main fingers are straight.
    fingers_straight = 0
    if _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160:
        fingers_straight += 1
    if _angle(landmark_list[9], landmark_list[10], landmark_list[12]) > 160:
        fingers_straight += 1
    if _angle(landmark_list[13], landmark_list[14], landmark_list[16]) > 160:
        fingers_straight += 1
    if _angle(landmark_list[17], landmark_list[18], landmark_list[20]) > 160:
        fingers_straight += 1

    # 2. Check if the thumb is bent inward.
    thumb_is_bent = False
    # Check angle of the thumb to ensure it's bent.
    angle_thumb = _angle(landmark_list[2], landmark_list[3], landmark_list[4])
    # Check distance from thumb tip to the base of the pinky.
    dist_thumb_to_pinky_base = _distance(landmark_list[4], landmark_list[17])
    palm_width = _distance(landmark_list[5], landmark_list[17])
    
    if palm_width > 0 and angle_thumb < 130 and (dist_thumb_to_pinky_base / palm_width) < 0.7:
        thumb_is_bent = True

    # If at least 3 fingers are straight and the thumb is bent, it's '4'.
    if fingers_straight >= 3 and thumb_is_bent:
        return True

    return False

def detect_sign_5(landmark_list, debug=False):
    """
    Detects the sign for the number '5'.
    - All five fingers (Thumb, Index, Middle, Ring, Pinky) are straight and spread out.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # Check if all five fingers are straight.
    fingers_straight = 0
    # Thumb
    if _angle(landmark_list[1], landmark_list[2], landmark_list[4]) > 150:
        fingers_straight += 1
    # Index Finger
    if _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160:
        fingers_straight += 1
    # Middle Finger
    if _angle(landmark_list[9], landmark_list[10], landmark_list[12]) > 160:
        fingers_straight += 1
    # Ring Finger
    if _angle(landmark_list[13], landmark_list[14], landmark_list[16]) > 160:
        fingers_straight += 1
    # Pinky Finger
    if _angle(landmark_list[17], landmark_list[18], landmark_list[20]) > 160:
        fingers_straight += 1

    # If all 5 fingers are straight, it's the number '5'.
    if fingers_straight == 5:
        return True

    return False

def detect_sign_6(landmark_list, debug=False):
    """
    Detects the sign for the number '6'.
    - The tips of the Thumb and Pinky fingers are touching.
    - The other three fingers (Index, Middle, Ring) are straight up.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the three middle fingers are straight.
    fingers_straight = 0
    if _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160:
        fingers_straight += 1
    if _angle(landmark_list[9], landmark_list[10], landmark_list[12]) > 160:
        fingers_straight += 1
    if _angle(landmark_list[13], landmark_list[14], landmark_list[16]) > 160:
        fingers_straight += 1

    # 2. CRITICAL CHECK: The tips of the Thumb and Pinky must be touching.
    thumb_touches_pinky = False
    dist_thumb_to_pinky = _distance(landmark_list[4], landmark_list[20])
    palm_width = _distance(landmark_list[5], landmark_list[17])
    
    # The distance should be very small.
    if palm_width > 0 and (dist_thumb_to_pinky / palm_width) < 0.3:
        thumb_touches_pinky = True

    # If the main conditions are met, it's '6'.
    if fingers_straight >= 2 and thumb_touches_pinky: # Allow tolerance for one finger
        return True

    return False

def detect_sign_7(landmark_list, debug=False):
    """
    Detects the sign for the number '7'.
    - The tips of the Thumb and Ring fingers are touching.
    - The Index and Middle fingers are straight up.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the Index and Middle fingers are straight.
    index_is_straight = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160
    middle_is_straight = _angle(landmark_list[9], landmark_list[10], landmark_list[12]) > 160

    # 2. CRITICAL CHECK: The tips of the Thumb and Ring finger must be touching.
    thumb_touches_ring = False
    dist_thumb_to_ring = _distance(landmark_list[4], landmark_list[16])
    palm_width = _distance(landmark_list[5], landmark_list[17])
    
    # The distance should be very small.
    if palm_width > 0 and (dist_thumb_to_ring / palm_width) < 0.3:
        thumb_touches_ring = True
        
    # 3. Check if the Pinky finger is folded.
    pinky_is_folded = _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 100

    # If the main conditions are met, it's '7'.
    if index_is_straight and middle_is_straight and thumb_touches_ring and pinky_is_folded:
        return True

    return False

def detect_sign_8(landmark_list, debug=False):
    """
    Detects the sign for the number '8'.
    - The tips of the Thumb and Middle fingers are touching.
    - The other three fingers (Index, Ring, Pinky) are straight up.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the Index, Ring, and Pinky fingers are straight.
    fingers_straight = 0
    if _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160:
        fingers_straight += 1
    if _angle(landmark_list[13], landmark_list[14], landmark_list[16]) > 160:
        fingers_straight += 1
    if _angle(landmark_list[17], landmark_list[18], landmark_list[20]) > 160:
        fingers_straight += 1

    # 2. CRITICAL CHECK: The tips of the Thumb and Middle finger must be touching.
    thumb_touches_middle = False
    dist_thumb_to_middle = _distance(landmark_list[4], landmark_list[12])
    palm_width = _distance(landmark_list[5], landmark_list[17])
    
    # The distance should be very small.
    if palm_width > 0 and (dist_thumb_to_middle / palm_width) < 0.3:
        thumb_touches_middle = True

    # If the main conditions are met, it's '8'.
    if fingers_straight >= 2 and thumb_touches_middle: # Allow tolerance for one finger
        return True

    return False

def detect_sign_9(landmark_list, debug=False):
    """
    Detects the sign for the number '9'.
    - The tips of the Thumb and Index finger are touching.
    - The other three fingers (Middle, Ring, Pinky) are straight up.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the middle, ring, and pinky fingers are straight.
    fingers_straight = 0
    if _angle(landmark_list[9], landmark_list[10], landmark_list[12]) > 160:
        fingers_straight += 1
    if _angle(landmark_list[13], landmark_list[14], landmark_list[16]) > 160:
        fingers_straight += 1
    if _angle(landmark_list[17], landmark_list[18], landmark_list[20]) > 160:
        fingers_straight += 1

    # 2. Check if the index finger is curved to form the circle.
    index_is_curved = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) < 130

    # 3. CRITICAL CHECK: The tips of the Thumb and Index finger must be touching.
    thumb_touches_index = False
    dist_thumb_to_index = _distance(landmark_list[4], landmark_list[8])
    palm_width = _distance(landmark_list[5], landmark_list[17])

    if palm_width > 0 and (dist_thumb_to_index / palm_width) < 0.25:
        thumb_touches_index = True

    # If the main conditions are met, it's '9'.
    if fingers_straight >= 2 and index_is_curved and thumb_touches_index:
        return True

    return False

def detect_sign_A(landmark_list, debug=False):
    """
    An improved, more reliable function to detect the sign 'A'.
    - All four fingers are curled into a fist.
    - The thumb is straight and rests on the side of the index finger.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if all four fingers are folded into a fist.
    fingers_folded = 0
    # Index finger
    if _angle(landmark_list[5], landmark_list[6], landmark_list[8]) < 60:
        fingers_folded += 1
    # Middle finger
    if _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 60:
        fingers_folded += 1
    # Ring finger
    if _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 60:
        fingers_folded += 1
    # Pinky finger
    if _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 60:
        fingers_folded += 1

    # 2. Check if the thumb is straight.
    thumb_is_straight = False
    if _angle(landmark_list[1], landmark_list[2], landmark_list[4]) > 150:
        thumb_is_straight = True

    # 3. Check if the thumb is positioned on the side of the fist.
    # The thumb tip (4) should be near the middle joint of the index finger (6).
    thumb_on_side = False
    dist = _distance(landmark_list[4], landmark_list[6])
    # Normalize distance by the width of the palm
    palm_width = _distance(landmark_list[5], landmark_list[17])
    if palm_width > 0 and dist < palm_width * 0.6:
        thumb_on_side = True

    # 4. EXCLUSION RULE for 'T': Check that the thumb is NOT tucked between index and middle fingers.
    thumb_not_tucked_for_T = True
    thumb_tip = landmark_list[4]
    index_knuckle = landmark_list[5]
    middle_knuckle = landmark_list[9]
    # Check if thumb tip is horizontally between the knuckles and vertically below them.
    if min(index_knuckle[0], middle_knuckle[0]) < thumb_tip[0] < max(index_knuckle[0], middle_knuckle[0]) and thumb_tip[1] > index_knuckle[1]:
        thumb_not_tucked_for_T = False

    # If all conditions are met, it's the sign for 'A'.
    if fingers_folded >= 3 and thumb_is_straight and thumb_on_side and thumb_not_tucked_for_T:
        return True

    return False

def detect_sign_B(landmark_list, debug=False):
    """
    An improved, more reliable version for detecting the sign 'B'.
    - Four fingers (index, middle, ring, pinky) are straight up.
    - The thumb is bent into the palm.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the four fingers are straight by checking PIP and DIP joints.
    fingers_straight = 0
    finger_indices = [(5, 6, 7), (9, 10, 11), (13, 14, 15), (17, 18, 19)] # MCP, PIP, DIP
    finger_tip_indices = [8, 12, 16, 20]

    for i, (mcp, pip, dip) in enumerate(finger_indices):
        angle_pip = _angle(landmark_list[mcp], landmark_list[pip], landmark_list[dip])
        angle_dip = _angle(landmark_list[pip], landmark_list[dip], landmark_list[finger_tip_indices[i]])
        if angle_pip > 160 and angle_dip > 160:
            fingers_straight += 1

    # 2. Check if the thumb is bent inward
    # The thumb tip (4) should be close to the base of the index finger (5).
    thumb_bent = False
    # Check angle of the thumb to ensure it's bent
    angle_thumb = _angle(landmark_list[2], landmark_list[3], landmark_list[4])
    # Check distance from thumb tip to index finger base
    dist = _distance(landmark_list[4], landmark_list[5])
    # Normalize the distance based on the palm width
    palm_width = _distance(landmark_list[5], landmark_list[17])
    if palm_width > 0:
        # Thumb is bent (angle < 130) and its tip is close to the palm (dist < 50% of palm width)
        if angle_thumb < 130 and dist < palm_width * 0.5:
            thumb_bent = True

    # If at least 3 fingers are straight and the thumb is bent, it's 'B'.
    if fingers_straight >= 3 and thumb_bent: # Allow tolerance if one finger is slightly bent
        return True

    return False

def detect_sign_C(landmark_list, debug=False):
    """
    FINAL, most flexible version for sign 'C' with a crucial exclusion rule.
    - It rejects any sign that is a perfect 'O'.
    - It accepts a wide range of curves to detect both open and closed 'C' shapes.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False
 
    # --- METRICS FOR 'C' ---
    # This is the most important part to prevent confusion.
    # It's a closed circle, so it cannot be 'C'.
    angle_index = _angle(landmark_list[5], landmark_list[6], landmark_list[8])
    angle_middle = _angle(landmark_list[9], landmark_list[10], landmark_list[12])
    angle_thumb = _angle(landmark_list[2], landmark_list[3], landmark_list[4])
    dist = _distance(landmark_list[8], landmark_list[4])
    palm_width = _distance(landmark_list[5], landmark_list[17])
    gap_ratio = dist / palm_width if palm_width > 0 else 0

    # 1. Check for curved fingers (accepts a wide range).
    fingers_curved = 0
    if 70 < angle_index < 160: # Made stricter
        fingers_curved += 1
    if 70 < angle_middle < 160: # Made stricter
        fingers_curved += 1
        
    # 2. Check for a curved thumb.
    thumb_curved = 80 < angle_thumb < 180

    # 3. CRITICAL CHECK: There MUST be a noticeable gap.
    # This is the key difference between a closed 'C' and an 'O'.
    gap_is_present = gap_ratio > 0.35 # Slightly increase minimum gap

    # If the fingers are curved and there is a clear gap, it's 'C'.
    if fingers_curved >= 2 and thumb_curved and gap_is_present:
        return True

    return False

def detect_sign_D(landmark_list, debug=False):
    """
    Detects the sign 'D' using a rule-based approach.
    - The index finger is straight up.
    - The tips of the thumb, middle, ring, and pinky fingers touch, forming a circle.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the index finger is straight.
    index_is_straight = False
    angle_index_pip = _angle(landmark_list[5], landmark_list[6], landmark_list[7])
    angle_index_dip = _angle(landmark_list[6], landmark_list[7], landmark_list[8])
    if angle_index_pip > 160 and angle_index_dip > 160:
        index_is_straight = True

    # 2. Check if the other fingers form a circle.
    # We do this by checking if their tips are all very close to each other.
    circle_fingers_tips = [landmark_list[4], landmark_list[12], landmark_list[16], landmark_list[20]]
    
    # Find the maximum distance between any two of these fingertips
    max_dist = 0
    for i in range(len(circle_fingers_tips)):
        for j in range(i + 1, len(circle_fingers_tips)):
            dist = _distance(circle_fingers_tips[i], circle_fingers_tips[j])
            if dist > max_dist:
                max_dist = dist
                
    # Normalize this distance by the palm width to make it scale-invariant
    palm_width = _distance(landmark_list[5], landmark_list[17])
    
    circle_is_formed = False
    if palm_width > 0 and (max_dist / palm_width) < 0.5: # The cluster of tips should be smaller than 50% of the palm width
        circle_is_formed = True

    # If the index is straight and the other fingers form a circle, it's 'D'.
    if index_is_straight and circle_is_formed:
        return True

    return False

def detect_sign_E(landmark_list, debug=False):
    """
    REVISED: Detects the sign 'E'.
    - Index, Middle, and Ring fingers are folded.
    - The thumb is tucked UNDERNEATH these fingers.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the main fingers are folded.
    index_folded = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) < 100
    middle_folded = _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 100
    ring_folded = _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100
    
    # 2. CRITICAL CHECK: The thumb must be tucked UNDER the fingers.
    # This means the thumb tip's y-coordinate should be lower (greater value)
    # than the y-coordinate of the knuckles of the folded fingers.
    thumb_is_tucked = False
    thumb_tip = landmark_list[4]
    index_knuckle = landmark_list[5]
    ring_knuckle = landmark_list[13]

    # Check if thumb tip is vertically below the knuckles and horizontally between them.
    # This logic is now for 'E'.
    if thumb_tip[1] > index_knuckle[1] and \
       (min(index_knuckle[0], ring_knuckle[0]) < thumb_tip[0] < max(index_knuckle[0], ring_knuckle[0])):
        thumb_is_tucked = True

    # If the first three fingers are folded and the thumb is tucked, it's 'E'.
    if index_folded and middle_folded and ring_folded and thumb_is_tucked:
        return True

    return False

def detect_sign_F(landmark_list, debug=False):
    """
    Detects the sign 'F' using a rule-based approach (like an 'OK' sign).
    - The tips of the thumb and index finger touch.
    - The middle, ring, and pinky fingers are straight up.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the middle, ring, and pinky fingers are straight.
    fingers_straight = 0
    # Middle finger
    if _angle(landmark_list[9], landmark_list[10], landmark_list[12]) > 160:
        fingers_straight += 1
    # Ring finger
    if _angle(landmark_list[13], landmark_list[14], landmark_list[16]) > 160:
        fingers_straight += 1
    # Pinky finger
    if _angle(landmark_list[17], landmark_list[18], landmark_list[20]) > 160:
        fingers_straight += 1

    # 2. Check if the index finger is curved.
    index_is_curved = False
    if _angle(landmark_list[5], landmark_list[6], landmark_list[8]) < 130:
        index_is_curved = True

    # 3. Check if the thumb tip (4) is touching the index finger tip (8).
    thumb_touches_index = False
    dist_thumb_to_index = _distance(landmark_list[4], landmark_list[8])
    palm_width = _distance(landmark_list[5], landmark_list[17])
    
    if palm_width > 0 and (dist_thumb_to_index / palm_width) < 0.25:
        thumb_touches_index = True

    # If at least two of the three upper fingers are straight, and the thumb touches the index, it's 'F'.
    if fingers_straight == 3 and index_is_curved and thumb_touches_index:
        return True

    return False

def detect_sign_FARHAN(landmark_list, debug=False):
    """
    Detects the custom sign for the name 'FARHAN', which uses the 'B' handshape.
    - The four main fingers are straight up.
    - The thumb is folded into the palm.
    This is an alias for detect_sign_B as the gesture is identical.
    """
    # The sign for 'FARHAN' in this context is the same as 'B'.
    # Reusing the existing function avoids code duplication and keeps the logic consistent.
    return detect_sign_B(landmark_list, debug=debug)




def detect_sign_G(landmark_list, debug=False):
    """
    Detects the sign 'G' using a rule-based approach.
    - The Index finger and Thumb are straight and point horizontally.
    - They should be roughly parallel to each other.
    - The other three fingers (Middle, Ring, Pinky) are folded into a fist.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the Index finger is straight.
    index_is_straight = False
    if _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160:
        index_is_straight = True

    # 2. Check if the Thumb is straight.
    thumb_is_straight = False
    if _angle(landmark_list[2], landmark_list[3], landmark_list[4]) > 150:
        thumb_is_straight = True

    # 3. Check if the other three fingers are folded.
    fingers_folded = 0
    # Middle finger
    if _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 100:
        fingers_folded += 1
    # Ring finger
    if _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100:
        fingers_folded += 1
    # Pinky finger
    if _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 100:
        fingers_folded += 1
    
    # 4. Check for horizontal orientation of Index and Thumb.
    # The vertical distance between the tip and base should be small.
    is_horizontal = False
    index_y_diff = abs(landmark_list[8][1] - landmark_list[5][1])
    thumb_y_diff = abs(landmark_list[4][1] - landmark_list[2][1])
    palm_height = _distance(landmark_list[0], landmark_list[9]) # Approx height

    if palm_height > 0 and (index_y_diff / palm_height) < 0.3 and (thumb_y_diff / palm_height) < 0.3:
        is_horizontal = True

    # 5. Check if index and thumb tips are above the other finger tips
    other_fingers_y = (landmark_list[12][1] + landmark_list[16][1] + landmark_list[20][1]) / 3
    is_above = False
    if landmark_list[8][1] < other_fingers_y and landmark_list[4][1] < other_fingers_y:
        is_above = True

    # 6. Add a specific check that the middle finger is folded to distinguish from 'H'.
    middle_is_folded = False
    if _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 100:
        middle_is_folded = True

    # If all conditions are met, it's 'G'.
    if index_is_straight and thumb_is_straight and fingers_folded >= 2 and is_horizontal and is_above and middle_is_folded:
        return True

    return False

def detect_sign_H(landmark_list, debug=False):
    """
    A final, more reliable version for detecting the sign 'H'.
    The thresholds for straightness, closeness, and orientation have been relaxed.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if Index and Middle fingers are reasonably straight.
    # The previous threshold of > 160 was too strict.
    index_is_straight = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 155
    middle_is_straight = _angle(landmark_list[9], landmark_list[10], landmark_list[12]) > 155

    # 2. Check if Index and Middle finger tips are close together.
    # The previous ratio of < 0.4 was too strict.
    tips_are_close = False
    dist_tips = _distance(landmark_list[8], landmark_list[12])
    palm_width = _distance(landmark_list[5], landmark_list[17])
    if palm_width > 0 and (dist_tips / palm_width) < 0.5: # Allow a slightly wider gap
        tips_are_close = True

    # 3. Check if the other fingers are folded.
    ring_is_folded = _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 110
    pinky_is_folded = _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 110

    # 4. Check for horizontal orientation.
    # The previous ratio of < 0.4 was too strict for tilting.
    is_horizontal = False
    index_y_diff = abs(landmark_list[8][1] - landmark_list[5][1])
    middle_y_diff = abs(landmark_list[12][1] - landmark_list[9][1])
    palm_height = _distance(landmark_list[0], landmark_list[9])
    if palm_height > 0 and (index_y_diff / palm_height) < 0.5 and (middle_y_diff / palm_height) < 0.5:
        is_horizontal = True

    # If all primary conditions are met, it's 'H'.
    if index_is_straight and middle_is_straight and tips_are_close and ring_is_folded and is_horizontal:
        return True

    return False

def detect_sign_I(landmark_list, debug=False):
    """
    Detects the sign 'I' using a rule-based approach.
    - The Pinky finger is straight up.
    - The other three fingers (Index, Middle, Ring) are folded into a fist.
    - The Thumb is folded over the other fingers.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the Pinky finger is straight.
    pinky_is_straight = False
    if _angle(landmark_list[17], landmark_list[18], landmark_list[20]) > 160:
        pinky_is_straight = True

    # 2. Check if the other three fingers are folded.
    fingers_folded = 0
    # Index finger
    if _angle(landmark_list[5], landmark_list[6], landmark_list[8]) < 100:
        fingers_folded += 1
    # Middle finger
    if _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 100:
        fingers_folded += 1
    # Ring finger
    if _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100:
        fingers_folded += 1

    # 3. Check if the thumb is folded across the fingers.
    thumb_is_folded = False
    if _angle(landmark_list[2], landmark_list[3], landmark_list[4]) < 130:
        thumb_is_folded = True

    # If the pinky is straight and the other fingers are folded, it's 'I'.
    if pinky_is_straight and fingers_folded >= 2 and thumb_is_folded:
        return True

    return False

def detect_sign_I_LOVE_YOU(landmark_list, debug=False):
    """
    Detects the 'I LOVE YOU' sign.
    - The Thumb, Index, and Pinky fingers are straight and extended.
    - The Middle and Ring fingers are folded down.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if Thumb, Index, and Pinky are straight.
    thumb_is_straight = _angle(landmark_list[1], landmark_list[2], landmark_list[4]) > 150
    index_is_straight = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160
    pinky_is_straight = _angle(landmark_list[17], landmark_list[18], landmark_list[20]) > 160

    # 2. Check if the Middle and Ring fingers are folded.
    middle_is_folded = _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 100
    ring_is_folded = _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100

    # If all conditions are met, it's the 'I LOVE YOU' sign.
    if thumb_is_straight and index_is_straight and pinky_is_straight and middle_is_folded and ring_is_folded:
        return True

    return False

def detect_sign_J(landmark_list, debug=False):
    """
    Detects the STATIC sign 'J' using a rule-based approach (no movement).
    - The Pinky finger is straight and points horizontally.
    - The other three fingers (Index, Middle, Ring) are folded into a fist.
    - The Thumb is folded over the other fingers.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the Pinky finger is straight.
    pinky_is_straight = _angle(landmark_list[17], landmark_list[18], landmark_list[20]) > 160

    # 2. Check if the other three fingers are folded.
    fingers_folded = 0
    if _angle(landmark_list[5], landmark_list[6], landmark_list[8]) < 100:
        fingers_folded += 1
    if _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 100:
        fingers_folded += 1
    if _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100:
        fingers_folded += 1

    # 3. Check for the HORIZONTAL orientation of the Pinky.
    # The vertical distance (y-diff) between the tip and base should be small.
    is_horizontal = False
    pinky_y_diff = abs(landmark_list[20][1] - landmark_list[17][1])
    palm_height = _distance(landmark_list[0], landmark_list[9]) # Approx height

    if palm_height > 0 and (pinky_y_diff / palm_height) < 0.3:
        is_horizontal = True

    # If the pinky is straight and horizontal, and other fingers are folded, it's 'J'.
    if pinky_is_straight and fingers_folded >= 2 and is_horizontal:
        return True

    return False

def detect_sign_K(landmark_list, debug=False):
    """
    UPDATED to be stricter. Detects the sign 'K'.
    - Index and Middle fingers point UPWARDS.
    - Thumb is placed between them.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if Index and Middle fingers are straight.
    index_is_straight = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160
    middle_is_straight = _angle(landmark_list[9], landmark_list[10], landmark_list[12]) > 160
 
    # ---> START OF NEW, CRITICAL CHECK <---
    # 2. Fingers MUST point UPWARDS.
    # The y-coordinate of the tips must be smaller than the y-coordinate of the knuckles.
    is_upward = False
    if landmark_list[8][1] < landmark_list[6][1] and landmark_list[12][1] < landmark_list[10][1]:
        is_upward = True
    # ---> END OF NEW, CRITICAL CHECK <---
 
    # 3. Check that the thumb is positioned between the fingers.
    thumb_is_between = False
    thumb_tip = landmark_list[4]
    index_base = landmark_list[5] # MCP of index
    middle_base = landmark_list[9] # MCP of middle
    if index_base[0] < thumb_tip[0] < middle_base[0] or \
       middle_base[0] < thumb_tip[0] < index_base[0]:
        if abs(thumb_tip[1] - index_base[1]) < abs(index_base[1] - landmark_list[6][1]):
             thumb_is_between = True

    # Ring and Pinky must be folded.
    ring_is_folded = _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100
    pinky_is_folded = _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 100
    
    # If all conditions are met, it's 'K'.
    if index_is_straight and middle_is_straight and is_upward and thumb_is_between and ring_is_folded:
        return True

    return False

def detect_sign_M(landmark_list, debug=False):
    """
    Detects the sign 'M' using a rule-based approach.
    - The fist is closed with the Index, Middle, and Ring fingers folded over.
    - The thumb is tucked underneath these three fingers.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the three main fingers are folded tightly.
    index_folded = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) < 100
    middle_folded = _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 100
    ring_folded = _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100

    # 2. CRITICAL CHECK: The thumb must be tucked under THREE fingers.
    # We check this by seeing if the thumb tip is horizontally between the
    # index knuckle (5) and the ring knuckle (13).
    thumb_is_tucked_for_M = False
    thumb_tip = landmark_list[4]
    index_knuckle = landmark_list[5]
    ring_knuckle = landmark_list[13]

    if thumb_tip[1] > index_knuckle[1]: # Thumb must be below knuckles
        if min(index_knuckle[0], ring_knuckle[0]) < thumb_tip[0] < max(index_knuckle[0], ring_knuckle[0]):
            thumb_is_tucked_for_M = True

    if index_folded and middle_folded and ring_folded and thumb_is_tucked_for_M:
        return True

    return False

def detect_sign_N(landmark_list, debug=False):
    """
    Detects the sign 'N' using a rule-based approach.
    - The fist is closed with the Index and Middle fingers folded over.
    - The thumb is tucked specifically underneath these two fingers.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the Index and Middle fingers are folded.
    index_folded = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) < 110
    middle_folded = _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 110
    
    # 2. CRITICAL CHECK: The thumb must be tucked under the first TWO fingers.
    thumb_is_tucked_for_N = False
    thumb_tip = landmark_list[4]
    index_knuckle = landmark_list[5]
    middle_knuckle = landmark_list[9]
    
    # Vertically, thumb tip must be lower than the knuckles.
    if thumb_tip[1] > index_knuckle[1]:
        # Horizontally, thumb tip must be between the index and middle knuckles.
        # This is the key difference from 'M'.
        if min(index_knuckle[0], middle_knuckle[0]) < thumb_tip[0] < max(index_knuckle[0], middle_knuckle[0]):
            thumb_is_tucked_for_N = True

    # If the first two fingers are folded and the thumb is correctly tucked, it's 'N'.
    if index_folded and middle_folded and thumb_is_tucked_for_N:
        return True

    return False

def detect_sign_P(landmark_list, debug=False):
    """
    Detects the sign 'P', which is an inverted 'K' shape.
    - Index and Middle fingers point DOWNWARDS.
    - Ring and Pinky fingers are folded.
    - The thumb tip is placed between the Index and Middle fingers.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if Index and Middle fingers are straight.
    index_is_straight = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160
    middle_is_straight = _angle(landmark_list[9], landmark_list[10], landmark_list[12]) > 160

    # 2. CRITICAL CHECK: Fingers MUST point DOWNWARDS.
    # The y-coordinate of the tips must be greater than the y-coordinate of the knuckles.
    is_downward = False
    if landmark_list[8][1] > landmark_list[6][1] and landmark_list[12][1] > landmark_list[10][1]:
        is_downward = True

    # 3. Check that the thumb is positioned between the fingers.
    thumb_is_between = False
    thumb_tip = landmark_list[4]
    index_base = landmark_list[5]
    middle_base = landmark_list[9]    
    if index_base[0] < thumb_tip[0] < middle_base[0] or \
       middle_base[0] < thumb_tip[0] < index_base[0]:
        thumb_is_between = True

    # 4. Ring and Pinky must be folded.
    ring_is_folded = _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 110
    pinky_is_folded = _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 110

    # If all conditions are met, it's 'P'.
    if index_is_straight and middle_is_straight and is_downward and thumb_is_between and ring_is_folded and pinky_is_folded:
        return True

    return False

def detect_sign_L(landmark_list, debug=False):
    """
    Detects the sign 'L' using a rule-based approach.
    - The Index finger is straight up.
    - The Thumb is straight out to the side.
    - They form a roughly 90-degree angle.
    - The other three fingers are folded.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the Index finger is straight.
    index_is_straight = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160

    # 2. Check if the Thumb is straight.
    thumb_is_straight = _angle(landmark_list[1], landmark_list[2], landmark_list[4]) > 150

    # 3. Check if the other three fingers are folded.
    middle_is_folded = _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 100
    ring_is_folded = _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100
    pinky_is_folded = _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 100

    # 4. CRITICAL CHECK: The angle between the thumb and index finger must be near 90 degrees.
    # We check the angle formed at the base of the index finger (landmark 5).
    is_L_shape = False
    angle_L = _angle(landmark_list[4], landmark_list[5], landmark_list[8])
    if 70 < angle_L < 120: # Allow a generous range around 90 degrees
        is_L_shape = True

    # If all conditions are met, it's 'L'.
    if index_is_straight and thumb_is_straight and middle_is_folded and ring_is_folded and pinky_is_folded and is_L_shape:
        return True

    return False

def detect_sign_Q(landmark_list, debug=False):
    """
    Detects the sign 'L' using a rule-based approach.
    - The Index finger is straight up.
    - The Thumb is straight out to the side.
    - They form a roughly 90-degree angle.
    - The other three fingers are folded.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the Index finger and Thumb are straight.
    index_is_straight = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160
    thumb_is_straight = _angle(landmark_list[1], landmark_list[2], landmark_list[4]) > 150

    # 2. Check if the other three fingers are folded.
    middle_folded = _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 100
    ring_folded = _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100
    pinky_folded = _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 100

    # 3. CRITICAL CHECK: Fingers MUST point DOWNWARDS.
    # The y-coordinate of the tips must be greater than the y-coordinate of the bases.
    is_downward = False
    # Check if index finger tip (8) is below its MCP (5)
    # Check if thumb tip (4) is below its IP (2)
    index_downward = landmark_list[8][1] > landmark_list[5][1]
    thumb_downward = landmark_list[4][1] > landmark_list[2][1]

    if index_downward and thumb_downward:
        is_downward = True

    # If all conditions are met, it's 'Q'.
    if index_is_straight and thumb_is_straight and middle_folded and ring_folded and pinky_folded and is_downward:
        return True
    
    return False

def detect_sign_R(landmark_list, debug=False):
    """
    Detects the sign 'R' using a rule-based approach.
    - Index and Middle fingers are straight and crossed over each other.
    - Ring and Pinky fingers are folded.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if Index and Middle fingers are straight.
    index_is_straight = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160
    middle_is_straight = _angle(landmark_list[9], landmark_list[10], landmark_list[12]) > 160

    # 2. Check if Ring and Pinky fingers are folded.
    ring_is_folded = _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100
    pinky_is_folded = _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 100

    # 3. CRITICAL CHECK: The fingers must be crossed.
    # We check this by comparing the horizontal (x) positions of the bases and tips.
    # If one finger starts on the left but ends on the right of the other, they are crossed.
    fingers_are_crossed = False
    index_base_x = landmark_list[5][0]
    middle_base_x = landmark_list[9][0]
    index_tip_x = landmark_list[8][0]
    middle_tip_x = landmark_list[12][0]

    # Check for crossing in either direction
    if (index_base_x < middle_base_x and index_tip_x > middle_tip_x) or \
       (index_base_x > middle_base_x and index_tip_x < middle_tip_x):
        fingers_are_crossed = True

    # If all conditions are met, it's 'R'.
    if index_is_straight and middle_is_straight and ring_is_folded and pinky_is_folded and fingers_are_crossed:
        return True

    return False

def detect_sign_S(landmark_list, debug=False):
    """
    Detects the sign 'S' using a rule-based approach.
    - All four fingers are curled into a tight fist.
    - The thumb is positioned across the front of the folded fingers.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if all four fingers are folded into a fist.
    fingers_folded = 0
    if _angle(landmark_list[5], landmark_list[6], landmark_list[8]) < 100:
        fingers_folded += 1
    if _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 100:
        fingers_folded += 1
    if _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100:
        fingers_folded += 1
    if _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 100:
        fingers_folded += 1

    # 2. CRITICAL CHECK: The thumb must be across the front of the fist.
    # The thumb tip (4) should be close to the knuckles of the index (5) or middle finger (9).
    thumb_in_front = False
    dist_to_index_knuckle = _distance(landmark_list[4], landmark_list[5])
    dist_to_middle_knuckle = _distance(landmark_list[4], landmark_list[9])
    palm_width = _distance(landmark_list[5], landmark_list[17])
    
    if palm_width > 0:
        # Check if the thumb tip is close to the front knuckles.
        if (dist_to_index_knuckle / palm_width) < 0.5 or \
           (dist_to_middle_knuckle / palm_width) < 0.5:
            # Also, ensure thumb is not on the side like 'A'.
            # For 'S', the thumb tip is usually vertically aligned or lower than the index knuckle.
            if landmark_list[4][1] > landmark_list[5][1] - (palm_width * 0.2):
                thumb_in_front = True

    # If at least 3 fingers are folded and the thumb is in front, it's 'S'.
    if fingers_folded >= 3 and thumb_in_front:
        return True

    return False

def detect_sign_T(landmark_list, debug=False):
    """
    Detects the sign 'T' using a rule-based approach.
    - The hand is in a fist.
    - The thumb is tucked between the index and middle fingers.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the fingers are folded into a fist.
    index_folded = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) < 100
    middle_folded = _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 100
    ring_folded = _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100
    pinky_folded = _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 100

    all_fingers_folded = index_folded and middle_folded and ring_folded and pinky_folded

    # 2. CRITICAL CHECK: The thumb must be tucked between the index and middle fingers.
    # The thumb tip should be vertically lower than the knuckles and horizontally between them.
    thumb_is_tucked_for_T = False
    thumb_tip = landmark_list[4]
    index_knuckle = landmark_list[5]
    middle_knuckle = landmark_list[9]

    if thumb_tip[1] > index_knuckle[1]: # Thumb is below the knuckles
        if min(index_knuckle[0], middle_knuckle[0]) < thumb_tip[0] < max(index_knuckle[0], middle_knuckle[0]):
            thumb_is_tucked_for_T = True

    # If the main fingers are folded and the thumb is correctly positioned, it's 'T'.
    if all_fingers_folded and thumb_is_tucked_for_T:
        return True

    return False

def detect_sign_U(landmark_list, debug=False):
    """
    Detects the sign 'U' using a rule-based approach.
    - Index and Middle fingers are straight up and held tightly together.
    - Ring and Pinky fingers are folded.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if Index and Middle fingers are straight.
    index_is_straight = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160
    middle_is_straight = _angle(landmark_list[9], landmark_list[10], landmark_list[12]) > 160

    # 2. Check if Ring and Pinky fingers are folded.
    ring_is_folded = _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100
    pinky_is_folded = _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 100

    # 3. CRITICAL CHECK: The tips of the Index and Middle fingers must be very close.
    # This is the key difference between 'U' and 'V'.
    tips_are_together = False
    dist_tips = _distance(landmark_list[8], landmark_list[12])
    palm_width = _distance(landmark_list[5], landmark_list[17])
    
    # The distance between tips should be less than 25% of the palm's width.
    if palm_width > 0 and (dist_tips / palm_width) < 0.25:
        tips_are_together = True
        
    # 4. EXCLUSION RULE for 'R': Ensure fingers are not crossed.
    fingers_not_crossed = True
    if (landmark_list[5][0] < landmark_list[9][0] and landmark_list[8][0] > landmark_list[12][0]) or \
       (landmark_list[5][0] > landmark_list[9][0] and landmark_list[8][0] < landmark_list[12][0]):
        fingers_not_crossed = False

    # If all conditions are met, it's 'U'.
    if index_is_straight and middle_is_straight and ring_is_folded and pinky_is_folded and tips_are_together and fingers_not_crossed:
        return True

    return False

def detect_sign_V(landmark_list, debug=False):
    """
    Detects the sign 'V' using a rule-based approach.
    - Index and Middle fingers are straight up and spread apart.
    - Excludes 'K' by checking the thumb position.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if Index and Middle fingers are straight.
    index_is_straight = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160
    middle_is_straight = _angle(landmark_list[9], landmark_list[10], landmark_list[12]) > 160

    # 2. Check if Ring and Pinky fingers are folded.
    ring_is_folded = _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100
    pinky_is_folded = _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 100

    # 3. CRITICAL CHECK: The tips of the Index and Middle fingers must be APART.
    tips_are_apart = False
    dist_tips = _distance(landmark_list[8], landmark_list[12])
    palm_width = _distance(landmark_list[5], landmark_list[17])
    
    # The distance between tips should be more than 30% of the palm's width.
    if palm_width > 0 and (dist_tips / palm_width) > 0.28:
        tips_are_apart = True
        
    # 4. EXCLUSION RULE: Check that the thumb is NOT between the fingers (to exclude 'K').
    thumb_not_between = True
    thumb_tip = landmark_list[4]
    index_base = landmark_list[5]
    middle_base = landmark_list[9]
    if min(index_base[0], middle_base[0]) < thumb_tip[0] < max(index_base[0], middle_base[0]):
        thumb_not_between = False

    # If all conditions are met, it's 'V'.
    if index_is_straight and middle_is_straight and ring_is_folded and pinky_is_folded and tips_are_apart and thumb_not_between:
        return True

    return False

def detect_sign_W(landmark_list, debug=False):
    """
    Detects the sign 'W' using a rule-based approach.
    - Index, Middle, and Ring fingers are straight up.
    - The Pinky finger is folded down, held by the thumb.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if Index, Middle, and Ring fingers are straight.
    fingers_straight = 0
    if _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160:
        fingers_straight += 1
    if _angle(landmark_list[9], landmark_list[10], landmark_list[12]) > 160:
        fingers_straight += 1
    if _angle(landmark_list[13], landmark_list[14], landmark_list[16]) > 160:
        fingers_straight += 1

    # 2. Check if the Pinky finger is folded.
    pinky_is_folded = _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 100

    # 3. Check if the thumb is holding the pinky.
    # The thumb tip (4) should be close to the pinky's base or middle joint (17 or 18).
    thumb_holds_pinky = False
    dist_thumb_to_pinky = _distance(landmark_list[4], landmark_list[18])
    palm_width = _distance(landmark_list[5], landmark_list[17])
    
    if palm_width > 0 and (dist_thumb_to_pinky / palm_width) < 0.7:
        thumb_holds_pinky = True

    # If the main conditions are met, it's 'W'.
    if fingers_straight >= 2 and pinky_is_folded and thumb_holds_pinky:
        return True

    return False

def detect_sign_X(landmark_list, debug=False):
    """
    Detects the sign 'X' using a rule-based approach.
    - The index finger is bent into a hook shape.
    - Other fingers (middle, ring, pinky) are folded into a fist.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. CRITICAL CHECK: The index finger must be hooked.
    # We check this by looking for a sharp angle at the middle joint (PIP).
    index_is_hooked = False
    angle_index_pip = _angle(landmark_list[5], landmark_list[6], landmark_list[7])
    # The angle should be bent, but not a full fist (e.g., between 70 and 130 degrees).
    if 70 < angle_index_pip < 130:
        index_is_hooked = True

    # 2. Check if the other three fingers are folded.
    fingers_folded = 0
    if _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 100:
        fingers_folded += 1
    if _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100:
        fingers_folded += 1
    if _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 100:
        fingers_folded += 1

    # If the index is hooked and the other fingers are folded, it's 'X'.
    if index_is_hooked and fingers_folded >= 2: # Allow some tolerance
        return True

    return False

def detect_sign_Y(landmark_list, debug=False):
    """
    Detects the sign 'Y' using a rule-based approach.
    - The Thumb and Pinky fingers are straight and extended.
    - The Index, Middle, and Ring fingers are folded into a fist.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the Thumb is straight and extended.
    thumb_is_straight = _angle(landmark_list[1], landmark_list[2], landmark_list[4]) > 150

    # 2. Check if the Pinky is straight and extended.
    pinky_is_straight = _angle(landmark_list[17], landmark_list[18], landmark_list[20]) > 160

    # 3. Check if the three middle fingers are folded.
    fingers_folded = 0
    if _angle(landmark_list[5], landmark_list[6], landmark_list[8]) < 100:
        fingers_folded += 1
    if _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 100:
        fingers_folded += 1
    if _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100:
        fingers_folded += 1

    # If the main conditions are met, it's 'Y'.
    if thumb_is_straight and pinky_is_straight and fingers_folded >= 2: # Allow some tolerance
        return True

    return False

def detect_sign_Z(landmark_list, debug=False):
    """
    Detects the STATIC sign 'Z' using a rule-based approach.
    - The Index finger is straight up.
    - The other fingers are folded into a fist.
    - This is distinguished from 'D' where other fingers form a circle.
    """
    if not landmark_list or len(landmark_list) < 21:
        return False

    # 1. Check if the Index finger is straight.
    index_is_straight = _angle(landmark_list[5], landmark_list[6], landmark_list[8]) > 160

    # 2. Check if the Middle, Ring, and Pinky fingers are folded.
    fingers_folded = 0
    if _angle(landmark_list[9], landmark_list[10], landmark_list[12]) < 100:
        fingers_folded += 1
    if _angle(landmark_list[13], landmark_list[14], landmark_list[16]) < 100:
        fingers_folded += 1
    if _angle(landmark_list[17], landmark_list[18], landmark_list[20]) < 100:
        fingers_folded += 1

    # 3. EXCLUSION RULE: Make sure it's not sign 'D'.
    # In sign 'D', the other fingertips are clustered. Here, they should not be.
    not_D_sign = True
    circle_fingers_tips = [landmark_list[4], landmark_list[12], landmark_list[16]]
    max_dist = 0
    for i in range(len(circle_fingers_tips)):
        for j in range(i + 1, len(circle_fingers_tips)):
            dist = _distance(circle_fingers_tips[i], circle_fingers_tips[j])
            if dist > max_dist:
                max_dist = dist
    palm_width = _distance(landmark_list[5], landmark_list[17])
    if palm_width > 0 and (max_dist / palm_width) < 0.5:
        not_D_sign = False # It's a circle, so it's likely 'D'

    # If the index is straight, others are folded, and it's not 'D', then it's 'Z'.
    if index_is_straight and fingers_folded >= 2 and not_D_sign:
        return True

    return False

import cv2
import mediapipe as mp
import copy
import itertools
from tensorflow import keras
import numpy as np
import pandas as pd
import string
import math

# load the saved model from file
model = keras.models.load_model("model.h5")

mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles
mp_hands = mp.solutions.hands

alphabet = ['1','2','3','4','5','6','7','8','9']
alphabet += list(string.ascii_uppercase)
# Add Malay words, names, and phrases
alphabet += ['AMIN', 'APA', 'BAIK', 'BELUM', 'HAJAR', 'I LOVE YOU', 
            'KHABAR', 'MAKAN', 'MALAM', 'PAGI', 'PETANG', 'SELAMAT', 
            'SUDAH', 'TENGAH HARI']
# functions
def calc_landmark_list(image, landmarks):
    image_width, image_height = image.shape[1], image.shape[0]

    landmark_point = []

    # Keypoint
    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        # landmark_z = landmark.z

        landmark_point.append([landmark_x, landmark_y])

    return landmark_point

def pre_process_landmark(landmark_list):
    temp_landmark_list = copy.deepcopy(landmark_list)

    # Convert to relative coordinates
    base_x, base_y = 0, 0
    for index, landmark_point in enumerate(temp_landmark_list):
        if index == 0:
            base_x, base_y = landmark_point[0], landmark_point[1]

        temp_landmark_list[index][0] = temp_landmark_list[index][0] - base_x
        temp_landmark_list[index][1] = temp_landmark_list[index][1] - base_y

    # Convert to a one-dimensional list
    temp_landmark_list = list(
        itertools.chain.from_iterable(temp_landmark_list))

    # Normalization
    max_value = max(list(map(abs, temp_landmark_list)))

    def normalize_(n):
        return n / max_value

    temp_landmark_list = list(map(normalize_, temp_landmark_list))

    return temp_landmark_list


def _distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _angle(a, b, c):
    """Return the angle ABC (in degrees) formed at point B by points A-B-C."""
    ab = (a[0] - b[0], a[1] - b[1])
    cb = (c[0] - b[0], c[1] - b[1])
    dot = ab[0] * cb[0] + ab[1] * cb[1]
    mag_ab = math.hypot(ab[0], ab[1])
    mag_cb = math.hypot(cb[0], cb[1])
    if mag_ab * mag_cb == 0:
        return 0.0
    # Clamp cos to [-1,1]
    cos_angle = max(-1.0, min(1.0, dot / (mag_ab * mag_cb)))
    return math.degrees(math.acos(cos_angle))


def draw_label_panel(image, lines, origin=(10, 30), padding=8, bg_color=(0,0,0), text_color=(255,255,255)):
    """Draw a small panel with multiple lines of text at origin (x,y) on image.
    lines: list of strings. Returns nothing (draws in-place).
    """
    x, y = origin
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 1

    # calculate size
    widths = []
    heights = []
    for line in lines:
        (w, h), _ = cv2.getTextSize(line, font, font_scale, thickness)
        widths.append(w)
        heights.append(h)
    box_w = max(widths) + padding * 2
    box_h = sum(heights) + padding * 2 + (len(lines)-1) * 6

    # top-left corner of rectangle
    rect_tl = (x - padding, y - padding)
    rect_br = (x - padding + box_w, y - padding + box_h)

    # draw filled rectangle with slight transparency
    overlay = image.copy()
    cv2.rectangle(overlay, rect_tl, rect_br, bg_color, -1)
    alpha = 0.6
    # draw panel with slight transparency (original behavior)
    cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)

    # draw each line
    cur_y = y
    for i, line in enumerate(lines):
        cv2.putText(image, line, (x, cur_y + heights[i]), font, font_scale, text_color, thickness, cv2.LINE_AA)
        cur_y += heights[i] + 6

# For webcam input:
cap = cv2.VideoCapture(0)
with mp_hands.Hands(
    model_complexity=0,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as hands:
    # Toggle this to True to get debugging metrics from rule checks
    SHOW_RULES_DEBUG = False
    while cap.isOpened():
        success, image = cap.read()
        # Flip the image horizontally for a selfie-view display.
        image = cv2.flip(image, 1)
        if not success:
            print("Ignoring empty camera frame.")
            # If loading a video, use 'break' instead of 'continue'.
            continue

        # To improve performance, optionally mark the image as not writeable to pass by reference.
        image.flags.writeable = False
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # Convert to RGB for MediaPipe
        results = hands.process(image)

        # Convert back to BGR for display
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # Optionally print MediaPipe result debug info
        SHOW_MEDIAPIPE_DEBUG = False
        if SHOW_MEDIAPIPE_DEBUG:
            # print which top-level attributes are present
            attrs = [a for a in dir(results) if not a.startswith('_')]
            print('MediaPipe results attrs:', ','.join(attrs))
            # handedness
            if results.multi_handedness:
                for i, h in enumerate(results.multi_handedness):
                    cls = h.classification[0]
                    print(f"Hand {i}: label={cls.label}, score={round(cls.score,3)}")
            # landmarks summary
            if results.multi_hand_landmarks:
                for i, lm_list in enumerate(results.multi_hand_landmarks):
                    # print first 3 landmarks as sample
                    sample = [(round(lm.x,3), round(lm.y,3), round(lm.z,3)) for lm in lm_list.landmark[:3]]
                    print(f"Hand {i} sample landmarks (first3): {sample}")

            # Note: image is already converted back to BGR above
        debug_image = copy.deepcopy(image)
        if results.multi_hand_landmarks:
            # Collect results for all hands
            hand_panels = []
            for hand_landmarks, handedness in zip(results.multi_hand_landmarks, results.multi_handedness):
                landmark_list = calc_landmark_list(debug_image, hand_landmarks)
                pre_processed_landmark_list = pre_process_landmark(landmark_list)
                # Draw hand landmarks using MediaPipe default styles (original behavior)
                # Draw hand landmarks
                mp_drawing.draw_landmarks(
                    image,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style())
                
                # Draw bounding box
                x_coords = [landmark.x for landmark in hand_landmarks.landmark]
                y_coords = [landmark.y for landmark in hand_landmarks.landmark]
                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)
                
                # Convert normalized coordinates to pixel coordinates
                h, w, _ = image.shape
                x_min, x_max = int(x_min * w), int(x_max * w)
                y_min, y_max = int(y_min * h), int(y_max * h)
                
                # Add padding to make box slightly larger
                padding = 20
                x_min = max(0, x_min - padding)
                y_min = max(0, y_min - padding)
                x_max = min(w, x_max + padding)
                y_max = min(h, y_max + padding)
                
                # Draw the bounding box
                cv2.rectangle(image, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
                
                df = pd.DataFrame(pre_processed_landmark_list).transpose()

                handedness_label = handedness.classification[0].label if handedness and hasattr(handedness, 'classification') and handedness.classification else None
                # Rule-based detection priority: A > B > C
                result_1 = detect_sign_1(landmark_list)
                result_2 = detect_sign_2(landmark_list)
                result_6 = detect_sign_6(landmark_list)
                result_7 = detect_sign_7(landmark_list)
                result_8 = detect_sign_8(landmark_list)
                result_9 = detect_sign_9(landmark_list)
                result_5 = detect_sign_5(landmark_list)
                result_4 = detect_sign_4(landmark_list)
                result_3 = detect_sign_3(landmark_list)
                result_A = detect_sign_A(landmark_list, debug=SHOW_RULES_DEBUG)
                is_A, debug_metrics_A = (result_A, None)
                if SHOW_RULES_DEBUG and isinstance(result_A, tuple):
                    is_A, debug_metrics_A = result_A
                result_B = detect_sign_B(landmark_list)
                result_C = detect_sign_C(landmark_list)
                result_D = detect_sign_D(landmark_list)
                result_FARHAN = detect_sign_FARHAN(landmark_list)
                result_E = detect_sign_E(landmark_list)
                result_F = detect_sign_F(landmark_list)
                result_G = detect_sign_G(landmark_list)
                result_H = detect_sign_H(landmark_list)
                result_I = detect_sign_I(landmark_list)
                result_I_LOVE_YOU = detect_sign_I_LOVE_YOU(landmark_list)
                result_J = detect_sign_J(landmark_list)
                result_M = detect_sign_M(landmark_list)
                result_N = detect_sign_N(landmark_list)
                result_0 = detect_sign_0(landmark_list)
                result_L = detect_sign_L(landmark_list)
                result_P = detect_sign_P(landmark_list)
                result_K = detect_sign_K(landmark_list)
                result_Q = detect_sign_Q(landmark_list)
                result_R = detect_sign_R(landmark_list)
                result_S = detect_sign_S(landmark_list)
                result_T = detect_sign_T(landmark_list)
                result_U = detect_sign_U(landmark_list)
                result_V = detect_sign_V(landmark_list)
                result_W = detect_sign_W(landmark_list)
                result_X = detect_sign_X(landmark_list)
                result_Y = detect_sign_Y(landmark_list)
                result_Z = detect_sign_Z(landmark_list)

                if result_0:
                    hand_panels.append({
                        'priority': 7, # Highest priority for a simple, common sign
                        'label': '0',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_1:
                    hand_panels.append({
                        'priority': 7, # Highest priority for a simple, common sign
                        'label': '1',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_I_LOVE_YOU:
                    hand_panels.append({
                        'priority': 8, # Very high priority for this unique sign
                        'label': 'I LOVE YOU',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })

                elif result_2:
                    hand_panels.append({
                        'priority': 7, # Highest priority for a simple, common sign
                        'label': '2',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_3:
                    hand_panels.append({
                        'priority': 7, # Highest priority for a simple, common sign
                        'label': '3',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_4:
                    hand_panels.append({
                        'priority': 7, # Highest priority for a simple, common sign
                        'label': '4',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_5:
                    hand_panels.append({
                        'priority': 7, # Highest priority for a simple, common sign
                        'label': '5',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_6:
                    hand_panels.append({
                        'priority': 7, # Highest priority for a simple, common sign
                        'label': '6',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_7:
                    hand_panels.append({
                        'priority': 7, # Highest priority for a simple, common sign
                        'label': '7',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_8:
                    hand_panels.append({
                        'priority': 7, # Highest priority for a simple, common sign
                        'label': '8',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_9:
                    hand_panels.append({
                        'priority': 7, # Highest priority for a simple, common sign
                        'label': '9',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })





                elif result_U:
                    hand_panels.append({
                        'priority': 6, # High priority to distinguish from V, H, K
                        'label': 'U',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_V: # Then check for V (fingers apart)
                    hand_panels.append({
                        'priority': 6, # Same high priority
                        'label': 'V',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_FARHAN:
                    hand_panels.append({
                        'priority': 1, # Same as other letters
                        'label': 'FARHAN',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })

                elif result_W:
                    hand_panels.append({
                        'priority': 1, # Same as other letters
                        'label': 'W',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_X:
                    hand_panels.append({
                        'priority': 1, # Same as other letters
                        'label': 'X',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_Y:
                    hand_panels.append({
                        'priority': 1, # Same as other letters
                        'label': 'Y',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_Z:
                    hand_panels.append({
                        'priority': 1, # Same as other letters
                        'label': 'Z',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })

                elif result_T:
                    hand_panels.append({
                        'priority': 5, # Highest priority fist-shape
                        'label': 'T',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_N:
                    hand_panels.append({
                        'priority': 4, # Higher priority than M
                        'label': 'N',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })

                elif result_S:
                    hand_panels.append({
                        'priority': 4, # Higher priority than 'A' to avoid misclassification
                        'label': 'S',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })

                elif is_A:
                    hand_panels.append({
                        'priority': 3,
                        'label': 'A',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': debug_metrics_A
                    })
                elif result_B:
                    hand_panels.append({
                        'priority': 2,
                        'label': 'B',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_R:
                    hand_panels.append({
                        'priority': 1, # Same as other letters
                        'label': 'R',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })

                elif result_Q:
                    hand_panels.append({
                        'priority': 1, # Same as other letters
                        'label': 'Q',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_C:
                    hand_panels.append({
                        'priority': 1,
                        'label': 'C',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_D:
                    hand_panels.append({
                        'priority': 1, # Same as C, can be adjusted
                        'label': 'D',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_E:
                    hand_panels.append({
                        'priority': 1, # Same as C, D
                        'label': 'E',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_F:
                    hand_panels.append({
                        'priority': 1, # Same as C, D, E
                        'label': 'F',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_G:
                    hand_panels.append({
                        'priority': 1, # Same as C, D, E, F
                        'label': 'G',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_H:
                    hand_panels.append({
                        'priority': 1, # Same as C, D, E, F, G
                        'label': 'H',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_I:
                    hand_panels.append({
                        'priority': 1, # Same as other letters
                        'label': 'I',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_J:
                    hand_panels.append({
                        'priority': 1, # Same as other letters
                        'label': 'J',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_K:
                    hand_panels.append({
                        'priority': 1, # Same as other letters
                        'label': 'K',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_L:
                    hand_panels.append({
                        'priority': 1, # Same as other letters
                        'label': 'L',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })
                elif result_M:
                    hand_panels.append({
                        'priority': 1, # Same as other letters
                        'label': 'M',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })

                elif result_P:
                    hand_panels.append({
                        'priority': 1, # Same as other letters
                        'label': 'P',
                        'method': 'rule-based',
                        'deteksi': 'Yes',
                        'conf_pct': 100,
                        'show_label': True,
                        'print_label': True,
                        'debug_metrics': None
                    })



                else:
                    try:
                        predictions = model.predict(df, verbose=0) # type: ignore
                        if len(predictions) > 0:  # Check if we got any predictions
                            predicted_classes = np.argmax(predictions, axis=1) # type: ignore
                            if len(predicted_classes) > 0 and predicted_classes[0] < len(alphabet):
                                label = alphabet[predicted_classes[0]]
                                conf = float(np.max(predictions)) # type: ignore
                            else:
                                label = '?'
                                conf = None
                        else:
                            label = '?'
                            conf = None
                    except Exception as e:
                        print(f"Prediction error: {e}")
                        label = '?'
                        conf = None
                    conf_pct = int(conf * 100) if conf is not None else None
                    
                    # Different confidence thresholds based on label type
                    SINGLE_CHAR_THRESHOLD = 85  # For numbers and letters
                    WORD_THRESHOLD = 90        # For Malay words
                    PHRASE_THRESHOLD = 95      # For phrases
                    
                    # Determine threshold based on label type
                    threshold = SINGLE_CHAR_THRESHOLD
                    if label in ['AMIN', 'APA', 'BAIK', 'BELUM', 'FARHAN', 'HAJAR', 'KHABAR', 'MAKAN', 'MALAM', 
                               'PAGI', 'PETANG', 'SELAMAT', 'SUDAH']:
                        threshold = WORD_THRESHOLD
                    elif label in ['I LOVE YOU', 'TENGAH HARI']:
                        threshold = PHRASE_THRESHOLD
                    
                    # Show label if confidence >= threshold
                    show_label = (label not in ('0', '1', '2', '3', '4', '5', '6', '7', '8', '9')) and (conf_pct is not None and conf_pct >= threshold)
                    
                    hand_panels.append({
                        'priority': 0,
                        'label': label,
                        'method': 'model',
                        # Consider detection "Yes" if confidence >= 85%
                        'deteksi': 'Yes' if conf_pct is not None and conf_pct >= threshold else 'No',
                        'conf_pct': conf_pct,
                        'show_label': show_label,
                        'print_label': show_label,
                        'debug_metrics': None
                    })
            # Pick the best hand to display (prefer rule-based A, else highest confidence)
            best = None
            for h in sorted(hand_panels, key=lambda x: (-x['priority'], -(x['conf_pct'] or 0))):
                best = h
                break
            if best and 'method' in best:
                lines = []
                if best.get('show_label', False):
                    lines.append(f"Label: {best.get('label','')}")
                else:
                    lines.append("Label:")
                # Capitalize method
                method_val = best.get('method','')
                method_str = 'Rule-Based' if method_val.lower() == 'rule-based' else 'Model'
                lines.append(f"Method: {method_str}")
                conf_pct = best.get('conf_pct', None)
                deteksi = best.get('deteksi', 'No')
                if conf_pct is not None:
                    lines.append(f"Deteksi: {deteksi} | Confidence: {conf_pct}%")
                else:
                    lines.append(f"Deteksi: {deteksi} | Confidence: N/A")
                draw_label_panel(image, lines, origin=(10, 30), bg_color=(0,128,0), text_color=(255,255,255))
                current_gesture = best.get('label', '') if best.get('print_label', False) else None
                
                # Only print if:
                # 1. We have a valid gesture AND
                # 2. Either:
                #    - We had no previous gesture (previous_gesture is None) OR
                #    - The current gesture is different from the previous one
                if current_gesture and current_gesture != previous_gesture:
                    print(current_gesture)
                    print("------------------------")
                
                # Update the previous gesture:
                # If we detect a valid gesture, store it
                # If we detect no gesture (current_gesture is None), reset previous_gesture to None
                previous_gesture = current_gesture
                if SHOW_RULES_DEBUG and best.get('debug_metrics', None):
                    y0 = 80
                    for k, v in best['debug_metrics'].items():
                        if isinstance(v, list):
                            v_str = ','.join([str(round(x,2)) for x in v])
                        else:
                            v_str = str(round(v,2))
                        txt = f"{k}: {v_str}"
                        cv2.putText(image, txt, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
                        y0 += 18
            else:
                # No hand detected: show empty panel
                lines = ["Label:", "Method: -", "Deteksi: No | Confidence: N/A"]
                draw_label_panel(image, lines, origin=(10, 30), bg_color=(0,128,0), text_color=(255,255,255))
        # output image
        cv2.imshow('Malaysian Sign Language Detector', image)
        if cv2.waitKey(5) & 0xFF == 27:
            break
    cap.release()
