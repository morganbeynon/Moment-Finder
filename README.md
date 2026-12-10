# Moment-Finder
A brief demo which using audio features to find interesting moments from a live performance and create three 20 seconds clips out of them.
It downloads the video and audio of a youtube video (currently hardcoded to Fontaines D.C.).
It uses chroma features to create novelty curves and RMS energy scores to select and rank 3 interesting moments and then uses FFmpeg to create three 20 second clips of the moments.

I would improve this by utilising video features to identify drops/key moments.
