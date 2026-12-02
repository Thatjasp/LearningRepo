# Compiling CUDA Programs
- Name: Jose Salinas
- Course: CS-6370
- Professor: Meilin Liu
- Date: 11/30/2026
- Project Name: Project 4 Histogram

## Histogram Program
- To compile  ```nvcc histogram.cu -o histogram -arch=sm_30```
- To start program ```./histogram```
- Prompting size of Thread Block
- You will be given an option to use histogram alg with or without shared memory.
- Lastly it will prompt a inputs from the user
- If yes you will be prompted width and height
- else you will be prompted just the length
```
Thread Block Size: <num>
Would you like the shared memory kernel? [y/n]
Would you like to input factored length (NxM)? [y/n] 
Input width: <num>
Input height: <num>
<or>
Input length: <num>
```




