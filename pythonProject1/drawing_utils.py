import cv2

def draw_face_label(frame, location, name):
    """
    Draws a rectangle and a label on a frame for a detected face.
    This version contains a bug where the text color is the same as the background.
    """
    top, right, bottom, left = location
    # Draw a rectangle around the face
    cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
    # Draw a filled rectangle for the name label
    cv2.rectangle(frame, (left, bottom - 35), (right, bottom), (0, 0, 255), cv2.FILLED)
    # Draw the name text (FIXED: color is now white)
    cv2.putText(frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
