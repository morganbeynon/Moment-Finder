import yt_dlp
import matplotlib.pyplot as plt 
import numpy as np
import subprocess
import os, librosa
import IPython.display as ipd
import libfmp.b
import libfmp.c3
import libfmp.c4
import libfmp.c6
import pandas as pd
import scipy.ndimage

#Helper function which downloads the video of requested track
def download_video(youtube_url, output_filename):
    ydl_opts = {
        'format': 'bestvideo+bestaudio/best',
        'merge_output_format': 'mp4',
        'outtmpl': output_filename + '.%(ext)s',
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([youtube_url])
        subprocess.run([
            'ffmpeg',
            '-y',
            '-i', output_filename + '.mp4',
            '-c:v', 'libx264',
            '-preset', 'fast',
            '-crf', '23',
            '-c:a', 'aac',
            '-b:a', '192k',
            '-movflags', '+faststart',
            output_filename + '_converted.mp4'
        ], check=True)

#Helper function which downloads the audio of the requested tracl from youtube
def download_audio(youtube_url, output_filename):
    ydl_opts = {
        'format': 'bestaudio/best',
        'postprocessors': [{
            'key': 'FFmpegExtractAudio',
            'preferredcodec': 'wav',
            'preferredquality': '192',
        }],
        'outtmpl': output_filename, # save as this filename
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([youtube_url])

download_video("https://www.youtube.com/watch?v=xM-FpzLASA4", "performance")
download_audio("https://www.youtube.com/watch?v=xM-FpzLASA4", "performance")

def calcChroma(wav):
  # load the audio file
    Fs = 22050
    x, Fs = librosa.load(wav, sr=Fs)
    x_duration = x.shape[0] / Fs
    #FFT window and hop size set
    N, H = 4096, 1024
    #Calculate the chromagrame using librosa function
    chromagram = librosa.feature.chroma_stft(
        y=x, sr=Fs, tuning=0, norm=2, hop_length=H, n_fft=N
    )
    Fs_C = Fs / H
    #Set smoothing rate
    L_smooth = 41
    H_down = 10
    #Apply downsample smoothing and normalise afterwards
    X, Fs_X = libfmp.c3.smooth_downsample_feature_sequence(
        chromagram, Fs_C,
        filt_len=L_smooth,
        down_sampling=H_down
    )

    X = libfmp.c3.normalize_feature_sequence(
        X, norm='2', threshold=0.001
    )

    return chromagram, X, Fs_X, x_duration, Fs, H, H_down
    
#Novelty curve 
def calcNoveltyCurve(X):
    #Calculate dot product
    S = libfmp.c4.compute_sm_dot(X, X)

    #Set kernel size as 20 and create a gaussian kernel
    L_kernel = 20 
    kernel_gauss = libfmp.c4.compute_kernel_checkerboard_gaussian(L=L_kernel, var=0.5)
    #Compute the novelty function using the Gaussian kernel on the SSM
    nov = libfmp.c4.compute_novelty_ssm(S, kernel=kernel_gauss, L=L_kernel, exclude=True)
    
    return nov 

def adaptivePeakPicking(score, Fs_X, min_distance=10):

    score_smooth = scipy.ndimage.gaussian_filter1d(
        score, sigma=2
    )

    median_len = 16
    threshold_local = (
        scipy.ndimage.median_filter(
            score_smooth, size=median_len
        ) + 0.005
    )

    peaks = []

    for i in range(1, len(score_smooth) - 1):
        if (score_smooth[i] > score_smooth[i-1]
            and score_smooth[i] > score_smooth[i+1]
            and score_smooth[i] > threshold_local[i]):

            if not peaks or (i - peaks[-1]) >= min_distance * Fs_X:
                peaks.append(i)

    peaks = np.array(peaks)
    timestamps = peaks / Fs_X

    return timestamps, score_smooth

def calcRMS(wav):
    Fs = 22050
    x, Fs = librosa.load(wav, sr=Fs)

    # Calculate RMS energy
    rms = librosa.feature.rms(
        y=x,
        frame_length=4096,
        hop_length=1024
    )[0]

    # Convert frame positions into seconds
    rms_times = librosa.frames_to_time(
        np.arange(len(rms)),
        sr=Fs,
        hop_length=1024
    )

    return rms, rms_times

audio_file = "performance.wav"

# Extract chroma features
chromagram, X, Fs_X, duration, Fs, H, H_down = calcChroma(audio_file)

# Calculate chroma novelty
nov = calcNoveltyCurve(X)

# Smooth novelty curve
import scipy.ndimage

nov_smooth = scipy.ndimage.gaussian_filter1d(nov, sigma=2)

# Calculate RMS energy
rms, rms_times = calcRMS(audio_file)

# Calculate positive changes in RMS
rms_change = np.diff(rms, prepend=rms[0])
rms_increase = np.maximum(rms_change, 0)

# Create time axis for novelty
time_axis = np.arange(len(nov_smooth)) / Fs_X

# Normalise both features
nov_norm = nov_smooth / (np.max(nov_smooth) + 1e-8)
rms_norm = rms_increase / (np.max(rms_increase) + 1e-8)

# Align RMS with novelty timestamps
rms_aligned = np.interp(
    time_axis,
    rms_times,
    rms_norm
)

# Combine features
combined_score = 0.7 * nov_norm + 0.3 * rms_aligned

# Detect peaks in combined score
timestamps, score_smooth = adaptivePeakPicking(
    combined_score, Fs_X
)

# Plot combined score
plt.figure(figsize=(14, 5))
plt.plot(time_axis, score_smooth, label="Combined score")

plt.scatter(
    timestamps,
    score_smooth[np.array(timestamps * Fs_X, dtype=int)],
    color="red",
    label="Detected moments"
)

plt.xlabel("Time (seconds)")
plt.ylabel("Moment score")
plt.title("Detected Musical Moments")
plt.legend()
plt.show()

print("Detected timestamps:", timestamps)
peak_indices = np.rint(timestamps * Fs_X).astype(int)
peakScore = score_smooth[peak_indices]
peakTime = np.array(timestamps)
peakScore = np.array(peakScore)
top_indices = np.argsort(peakScore)[-3:][::-1]

# Retrieve corresponding values from both arrays
top_values = peakScore[top_indices]
corresponding_values = peakTime[top_indices]

for i, moment in enumerate(corresponding_values):
    startTime = max(0, moment -5)
    subprocess.run([
        "ffmpeg",
        "-y",
        "-ss", str(startTime),
        "-i", "performance_converted.mp4",
        "-t", "20",
        "-c", "copy",
        f"moment_{i+1}.mp4"
    ], check=True)