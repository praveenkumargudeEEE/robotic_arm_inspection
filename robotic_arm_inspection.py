import cv2
import numpy as np
import time
import os
import math


class SmartRoboticArmInspection:
    def __init__(self):
        # Configuration Thresholds
        self.defect_area_threshold = 1200  # Minimum contour pixel area to classify as a defect
        self.report_path = "quality_inspection_report.csv"

        # Simulated Physical Robot Dimensions (Link lengths in cm)
        self.link1_len = 15.0
        self.link2_len = 12.0

        # Normal Sorting Positions (Defect drop-off coordinates in cm)
        self.reject_zone_x = 18.0
        self.reject_zone_y = 5.0

        # Initialize persistent logging report
        if not os.path.exists(self.report_path):
            with open(self.report_path, "w") as f:
                f.write("Timestamp,Total_Contours,Max_Defect_Area,Status,Joint1_Angle,Joint2_Angle\n")

    def calculate_inverse_kinematics(self, x, y):
        """
        Calculates the exact joint angles (theta1, theta2) required for a
        2-Degree-of-Freedom planar robotic arm to reach target coordinates (x, y).
        Uses geometric cosine laws for link placement.
        """
        try:
            # Distance from base to target
            r_sq = x ** 2 + y ** 2
            r = math.sqrt(r_sq)

            # Check if target is within physical reach workspace
            if r > (self.link1_len + self.link2_len) or r < abs(self.link1_len - self.link2_len):
                return 0.0, 0.0  # Out of reach protection

            # Cosine law for Theta 2
            cos_theta2 = (r_sq - self.link1_len ** 2 - self.link2_len ** 2) / (2 * self.link1_len * self.link2_len)
            sin_theta2 = math.sqrt(1 - max(-1.0, min(1.0, cos_theta2)) ** 2)
            theta2 = math.atan2(sin_theta2, cos_theta2)

            # Cosine law for Theta 1
            theta1 = math.atan2(y, x) - math.atan2(self.link2_len * sin_theta2,
                                                   self.link1_len + self.link2_len * cos_theta2)

            # Convert radians to degrees for actuator alignment
            return round(math.degrees(theta1), 1), round(math.degrees(theta2), 1)
        except Exception:
            return 0.0, 0.0

    def process_image_pipeline(self, frame):
        """
        Executes the Computer Vision pipeline:
        Grayscale -> Blur -> Canny Edge Detection -> Morphological Dilation -> Contour Finding
        """
        # 1. Image preprocessing transformations
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 40, 130)

        # Dilation to bridge tiny gaps in detected structural outlines
        kernel = np.ones((3, 3), np.uint8)
        dilated = cv2.dilate(edges, kernel, iterations=1)

        # 2. Extract contour structural maps
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return dilated, contours

    def log_inspection(self, count, max_area, status, t1, t2):
        """Appends system automation tracking entry data directly to csv filesystem."""
        timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
        with open(self.report_path, "a") as f:
            f.write(f"{timestamp},{count},{max_area},{status},{t1},{t2}\n")

    def execute_live_stream(self):
        # Open default computer imaging hardware index
        cap = cv2.VideoCapture(0)

        print("=== Industrial Quality Inspection Pipeline Booted ===")
        print(f"Defect Critical Area Limit Set To: {self.defect_area_threshold} pixels")
        print("Press 'q' key in the frame window to terminate execution loop safely.\n")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("[Error] Visual imaging channel feed unavailable.")
                break

            # Process frame through OpenCV pipeline modules
            processed_mask, contours = self.process_image_pipeline(frame)

            max_defect_area = 0
            defect_detected = False

            # Target visualization mapping
            for contour in contours:
                area = cv2.contourArea(contour)
                # Ignore negligible dust or noise particles below a threshold
                if area > 150:
                    # Draw blue contour boundaries for structural tracking tracking
                    cv2.drawContours(frame, [contour], -1, (255, 0, 0), 2)

                    if area > max_defect_area:
                        max_defect_area = area

                    # Evaluate if spatial area hits defect limits
                    if area > self.defect_area_threshold:
                        defect_detected = True
                        # Highlight specific anomaly points using red bounding rectangles
                        x_box, y_box, w_box, h_box = cv2.boundingRect(contour)
                        cv2.rectangle(frame, (x_box, y_box), (x_box + w_box, y_box + h_box), (0, 0, 255), 3)

            # 3. Decision Control Logic Engine
            if defect_detected:
                status = "REJECTED (Defective Component)"
                display_color = (0, 0, 255)  # Red indicator text

                # Command actuator targeting loop utilizing inverse kinematics logic equations
                joint1_deg, joint2_deg = self.calculate_inverse_kinematics(self.reject_zone_x, self.reject_zone_y)
            else:
                status = "PASSED (Quality Verified)"
                display_color = (0, 255, 0)  # Green indicator text
                joint1_deg, joint2_deg = 0.0, 0.0

            # Logging metrics periodically for anomalies
            if max_defect_area > self.defect_area_threshold:
                self.log_inspection(len(contours), round(max_defect_area, 1), "FAIL", joint1_deg, joint2_deg)

            # 4. Professional HUD System Status Text Overlays
            cv2.putText(frame, f"ARM SYSTEM TRACK: {status}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, display_color, 2)
            cv2.putText(frame, f"Active Contours Counted: {len(contours)}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 1)
            cv2.putText(frame, f"Max Tracked Defect Area: {round(max_defect_area, 1)} px", (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

            if defect_detected:
                cv2.putText(frame, f"IK Targets: J1={joint1_deg} deg, J2={joint2_deg} deg", (20, 145),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

            # Render visual viewports
            cv2.imshow("Main Inspection Output Display Window", frame)
            cv2.imshow("Edge Enhancement Analysis Mask Feed", processed_mask)

            # Exit cleanly if 'q' button sequence is pressed
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print(f"\n[Execution Done] Quality inspection sequence terminated. Logs stored inside '{self.report_path}'.")


if __name__ == "__main__":
    inspection_system = SmartRoboticArmInspection()
    inspection_system.execute_live_stream()