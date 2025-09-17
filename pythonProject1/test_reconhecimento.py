import unittest
from unittest.mock import patch
import numpy as np
from drawing_utils import draw_face_label

class TestDrawingUtils(unittest.TestCase):

    @patch('drawing_utils.cv2.putText')
    @patch('drawing_utils.cv2.rectangle')
    def test_draw_face_label_uses_contrasting_text_color(self, mock_rectangle, mock_putText):
        """
        Tests that the text color contrasts with the background.
        This test should fail with the buggy code and pass with the fixed code.
        """
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        location = (10, 60, 60, 10) # top, right, bottom, left
        name = "Test"

        draw_face_label(frame, location, name)

        # Assert that the color passed to putText is white (255, 255, 255)
        args, kwargs = mock_putText.call_args
        text_color = args[5]
        self.assertEqual(text_color, (255, 255, 255), "The text color should be white.")

if __name__ == '__main__':
    unittest.main()
