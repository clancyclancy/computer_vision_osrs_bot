<img width="1882" height="1050" alt="0" src="https://github.com/user-attachments/assets/cb3ceced-7ead-4736-9c10-0f09806398a3" />
Disclaimer
This project is for educational and personal use only. Automating gameplay violates OSRS’s Terms of Service. During testing of this project my test account was banned. 

OSRS Lumbridge Fishing & Cooking Bot
Automates fishing -> cooking -> banking -> fishing loop in Old School RuneScape using screen capture, image processing, and onscreen object detection. Includes a realtime dashboard UI, pathfinding on predefined map grids, and a finite state machine (FSM) to drive actions.

## Highlights
- State based loop capable of starting at any point in the automation cycle
- Screen-based "color bot", no injection or custom client needed
- Minimap template matching to locate player on static world/top floor maps
- A* pathfinding on discretized map grid

[![Watch the video](https://img.youtube.com/vi/OB_UskZ1ajc/maxresdefault.jpg)](https://youtu.be/OB_UskZ1ajc)
▶️ [**Watch the video on YouTube**](https://youtu.be/OB_UskZ1ajc)


Note: If you want CUDA-accelerated template matching, you’ll need an OpenCV build with CUDA support


## License

MIT License

Copyright (c) 2025

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
