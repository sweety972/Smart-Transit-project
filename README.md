Smart Transit Passenger Analytics System
AI-Based Real-Time Passenger Monitoring and Occupancy Analysis
Overview
The Smart Transit Passenger Analytics System is a computer-vision-based
project designed to detect people inside public transport vehicles and
support passenger occupancy monitoring.

The prototype uses a camera feed, OpenCV, and the YOLOv8n
object-detection model to identify people in video frames. The long-term
goal is to help transport authorities understand passenger occupancy and
provide useful occupancy information to passengers through a web or
mobile application.
Project status: This repository describes a prototype. Real-bus
deployment, centralized data storage, and a passenger-facing
application are future extensions unless separately implemented and
tested.

Objectives
- Detect people from a live camera feed or video.
- Process video frames using OpenCV.
- Use YOLOv8n to identify people in each frame.
- Support passenger occupancy estimation.
- Explore sharing occupancy information with transport authorities and
  passengers.
Technologies Used
- Python -- main programming language
- OpenCV -- camera access and video-frame processing
- Ultralytics YOLOv8n -- pretrained object-detection model
- Computer Vision and Deep Learning -- visual person detection
How It Works
1. OpenCV captures frames from a connected camera or video source.
2. YOLOv8n processes each frame.
3. The program selects detections belonging to the COCO person
   class.
4. The detections can be used to estimate the number of people visible
   in the current frame.
Important: A count of people detected in one frame is not
automatically the total number of passengers inside a bus. Reliable
onboard occupancy counting requires additional logic to track boarding
and alighting events, avoid duplicate counts, and handle people
temporarily hidden from the camera.
Requirements
- Python 3.9 or later (use a version supported by your installed
  Ultralytics release)
- A webcam or compatible video source
- Internet access for the first download of pretrained YOLO weights,
  if not already available
Installation
1. Clone the repository:
   git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
   cd YOUR-REPOSITORY
2. Create and activate a virtual environment (recommended).
   Windows
   python -m venv venv
   venv\Scripts\activate
   macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
3. Install the required packages:
   pip install opencv-python ultralytics
Running the Project
Run the Python file containing your camera and YOLO detection code:
python your_script_name.py
Replace your_script_name.py with the actual name of your Python file.
If your code loads YOLO("yolov8n.pt"), Ultralytics can download the
pretrained weights when they are not already available locally.
Model Information
This prototype uses YOLOv8n, the nano version of the YOLOv8
object-detection model. It uses pretrained weights and selects the COCO
person class.
- Confidence threshold: 0.50
- IoU threshold: 0.35
- COCO person class ID: 0
These are prototype configuration values; they do not represent measured
passenger-counting accuracy.
Current Prototype and Limitations
- Detection depends on camera position, lighting, image quality, and
  occlusion.
- People may be missed when hidden behind other passengers or outside
  the camera view.
- A single camera may not cover every area of a bus.
- Detecting people in a frame does not by itself identify whether they
  are boarding or leaving.
- The prototype is not yet a validated real-bus passenger-counting
  deployment.
Future Enhancements
- Test with representative videos recorded inside public transport
  vehicles.
- Add tracking and boarding/alighting event-counting logic.
- Evaluate counting performance against manually verified passenger
  counts.
- Explore multiple-camera coverage.
- Develop a backend service and database for occupancy updates.
- Build a passenger-facing web or mobile application after validating
  the occupancy data.
Privacy and Responsible Use
A real-world camera deployment should follow applicable privacy laws and
transport-authority policies. Obtain required permissions, inform
passengers where appropriate, restrict access to video, and protect
collected data.
Author
Sweety N
MCA Student, College of Engineering Trivandrum (CET)
License
Choose and add a license before allowing others to reuse, modify, or
distribute this project.
