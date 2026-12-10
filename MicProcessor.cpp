#include <iostream>
#include <vector>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <cmath>
#include <thread>
#include <chrono>
#include <cstdio>
#define FREQ 50000000 // clock frequency
#define SAMPLING_FREQ 16000
using namespace std;

std::vector<std::string> class_mapping = {
    "<unused>",
    "backward",
    "bed",
    "bird",
    "cat",
    "dog",
    "down",
    "eight",
    "five",
    "follow",
    "forward",
    "four",
    "go",
    "happy",
    "house",
    "learn",
    "left",
    "marvin",
    "nine",
    "no",
    "off",
    "on",
    "one",
    "right",
    "seven",
    "sheila",
    "six",
    "stop",
    "three",
    "tree",
    "two",
    "up",
    "visual",
    "wow",
    "yes",
    "zero",
    "_background_noise_"
};

string getCommand();

struct Mic{
    float MicM[SAMPLING_FREQ];
    float MicL[SAMPLING_FREQ];
    float MicR[SAMPLING_FREQ];
    float MicB[SAMPLING_FREQ];
    float MicF[SAMPLING_FREQ];
};

struct RMS{
    float maxArr[SAMPLING_FREQ];
    double rmsL, rmsR, rmsB, rmsF, maxRMS;
};

void printWAV(float buffer[SAMPLING_FREQ], int writeindex);
void sendInferenceSignal();
Mic sample(Mic m, int writeindex, float inM, float inL, float inR, float inB, float inF);
RMS maxRMS(const float l[], const float r[], const float b[], const float f[]);
double computeRMS(const float in[]);

Mic mic;

int main(){
    int writeindex = 0;
    int counter = 0;
    while(1){
        counter++;
        if(counter%3125==0){
            writeindex = (writeindex+1)%SAMPLING_FREQ;
            mic = sample(mic, writeindex, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f); //IMPLEMENT ADC INPUT HERE. MAKE SURE SAMPLE RANGE IS -1.0f <-> 1.0f
        }
        if(counter%FREQ==0){
            counter=0;
        }
        RMS rms = maxRMS(mic.MicL, mic.MicR, mic.MicB, mic.MicF);
        if(rms.maxRMS>0.2){ // PICK RMS THRESHOLD HERE
            printWAV(rms.maxArr, writeindex);
            string command = getCommand(); //THIS IS THE INFERENCED COMMAND
        }
    }
}

int sendAndGetInferenceSignal(){
    //filetransfer.py
    std::string scriptPath = "filetransfer.py";
    std::string command = "python " + scriptPath;

    // Executes the command and returns the script's exit code
    int exitCode = std::system(command.c_str());

    if (exitCode != 0) {
        std::cerr << "Script failed with exit code: " << exitCode << std::endl;
    }

    //triggerinference.py

    scriptPath = "triggerinference.py";
    command = "python " + scriptPath;

    // Executes the command and returns the script's exit code
    exitCode = std::system(command.c_str());

    if (exitCode != 0) {
        std::cerr << "Script failed with exit code: " << exitCode << std::endl;
    }

    //sleep
    std::this_thread::sleep_for(std::chrono::seconds(20)); // guess how long for inference
    //pullprediction.py
    scriptPath = "pullprediction.py";
    command = "python " + scriptPath;

    // Executes the command and returns the script's exit code
    exitCode = std::system(command.c_str());

    if (exitCode != 0) {
        std::cerr << "Script failed with exit code: " << exitCode << std::endl;
    }

    //read prediction.txt
    std::ifstream file("prediction.txt");

    // 2. Check if the file opened successfully
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file.\n";
        return -1;
    }

    // 3. Read line by line
    int num = -1;
    if (!(file >> num)) {
        std::cerr << "Error: Could not read prediction from file.\n";
        return -1;
    }
    std::cout << num << '\n';

    // 4. Close the file
    file.close();
    return num;
}

string getCommand(){
    int idx = sendAndGetInferenceSignal();
    if (idx < 0 || idx >= (int)class_mapping.size()) {
        return "<error>";
    }
    return class_mapping[idx];
}

void printWAV(float buffer[SAMPLING_FREQ], int writeindex){ // THIS FN WAS VIBECODED SO NEEDS TO BE CHECKED
    constexpr uint16_t channelCount = 1;
    constexpr uint16_t bitsPerSample = 16;
    constexpr uint16_t bytesPerSample = bitsPerSample / 8;
    constexpr uint32_t dataSize = SAMPLING_FREQ * channelCount * bytesPerSample;
    constexpr uint32_t riffSize = 36 + dataSize;
    constexpr uint32_t byteRate = SAMPLING_FREQ * channelCount * bytesPerSample;
    constexpr uint16_t blockAlign = channelCount * bytesPerSample;

    ofstream wav("output.wav", ios::binary | ios::trunc);
    if (!wav) {
        cerr << "Unable to open output.wav for writing\n";
        return;
    }

    // WAV integers are little-endian, so write them explicitly instead of
    // relying on the byte order of the machine running this program.
    auto writeU16 = [&wav](uint16_t value) {
        wav.put(static_cast<char>(value & 0xff));
        wav.put(static_cast<char>((value >> 8) & 0xff));
    };
    auto writeU32 = [&wav](uint32_t value) {
        wav.put(static_cast<char>(value & 0xff));
        wav.put(static_cast<char>((value >> 8) & 0xff));
        wav.put(static_cast<char>((value >> 16) & 0xff));
        wav.put(static_cast<char>((value >> 24) & 0xff));
    };

    wav.write("RIFF", 4);
    writeU32(riffSize);
    wav.write("WAVE", 4);
    wav.write("fmt ", 4);
    writeU32(16);                 // PCM fmt chunk size
    writeU16(1);                  // PCM encoding
    writeU16(channelCount);
    writeU32(SAMPLING_FREQ);
    writeU32(byteRate);
    writeU16(blockAlign);
    writeU16(bitsPerSample);
    wav.write("data", 4);
    writeU32(dataSize);

    for (int i = 0; i < SAMPLING_FREQ; ++i) {
        const int bufferIndex = (writeindex + i) % SAMPLING_FREQ;
        const float sample = std::max(-1.0f, std::min(1.0f, buffer[bufferIndex]));
        const int16_t pcm = static_cast<int16_t>(std::lround(sample * 32767.0f));
        writeU16(static_cast<uint16_t>(pcm));
    }

    if (!wav) {
        cerr << "Failed while writing output.wav\n";
    }
}

Mic sample(Mic m, int writeindex, float inM, float inL, float inR, float inB, float inF){
    m.MicM[writeindex] = inM;
    m.MicL[writeindex] = inL;
    m.MicR[writeindex] = inR;
    m.MicB[writeindex] = inB;
    m.MicF[writeindex] = inF;
    return m;
}

RMS maxRMS(const float l[], const float r[], const float b[], const float f[]){
    RMS out;
    out.rmsL = computeRMS(l);
    out.rmsR = computeRMS(r);
    out.rmsF = computeRMS(f);
    out.rmsB = computeRMS(b);
    double maxRMS = max({out.rmsL, out.rmsR, out.rmsF, out.rmsB});
    out.maxRMS = maxRMS;
    if(maxRMS==out.rmsL){
        std::copy(l, l + SAMPLING_FREQ, out.maxArr);
    }else if(maxRMS==out.rmsR){
        std::copy(r, r + SAMPLING_FREQ, out.maxArr);
    }else if(maxRMS==out.rmsF){
        std::copy(f, f + SAMPLING_FREQ, out.maxArr);
    }else if(maxRMS==out.rmsB){
        std::copy(b, b + SAMPLING_FREQ, out.maxArr);
    }
    return out;
}

double computeRMS(const float in[]) {
    double sum = 0.0;

    for (int i = 0; i < SAMPLING_FREQ; ++i) {
        sum += in[i] * in[i];
    }

    return std::sqrt(sum / SAMPLING_FREQ);
}
