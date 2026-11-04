# FM05 — AI-Based Visual Hazard Detection System

**ELE70A/B Capstone Project**

## Overview

This project aims to develop an AI-based visual hazard detection system for smart homes using computer vision and a Raspberry Pi. The system will monitor a camera feed to recognize humans, pets, and potentially hazardous situations.

## Current Features

- Human detection using YOLO26
- Human pose estimation and fall detection
- Detection of people, cats, and dogs
- Restricted-zone detection and warning messages

## Planned Features

- Child recognition
- Blocked-entrance detection
- Raspberry Pi Camera Module integration
- Wi-Fi communication and hazard notifications
- Web dashboard for monitoring hazard events

## Technologies

- Python
- OpenCV
- Ultralytics YOLO26
- Raspberry Pi
- GitHub

## Running the Prototype

Install Python dependencies:

`pip install -r requirements.txt`

Run the fall-detection prototype:

`python main.py`

Run restricted-zone detection:

`python restricted_zone.py`

Model weights will be downloaded automatically when required.

**Note:** This is an experimental engineering prototype, not a certified safety-monitoring device.