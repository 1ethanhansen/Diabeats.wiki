# 2019
## May
### 19-May-2019
[Fragmented ML on Android](https://podcasts.google.com/?feed=aHR0cHM6Ly9mcmFnbWVudGVkcG9kY2FzdC5jb20vZmVlZC8&episode=aHR0cHM6Ly9mcmFnbWVudGVkcG9kY2FzdC5jb20vP3A9NTMw)

### 28-May-2019
[Kotlin for Machine Learning - Reddit](https://www.reddit.com/r/Kotlin/comments/8w2fld/kotlin_for_machine_learning/)

[Deep Learning 4 Java](https://deeplearning4j.org/)

[Possible to have straight TF on android app, you just have to train on desktop](https://medium.com/@elye.project/applying-tensorflow-in-android-in-4-steps-to-recognize-superhero-f224597eb055)

[Firebase](https://firebase.google.com/)

[ML Kit](https://firebase.google.com/docs/ml-kit)

[ToS vs EULA vs SLA](https://www.termsfeed.com/blog/what-pick-saas-eula-sla-tos/)

[Do we actually need an EULA?](https://opensource.stackexchange.com/questions/2865/does-open-source-software-need-an-eula-to-protect-the-developer)

### 29-May-2019
[Wix logo generator](https://www.wix.com/logo/maker)

### 8-Jun-2019
[Tensorflow Lite for Android](https://youtu.be/JnhW5tQ_7Vo)

[Is time series supported on tf lite?](https://github.com/Microsoft/MMdnn/wiki/Deploy-your-TensorFlow-Lite-Model-in-Android)

[Supported operations TF lite](https://www.tensorflow.org/lite/guide/ops_compatibility)

This looks so perfect I think we should use it and maybe just leave Diabeats as a desktop app
[TF Probability STS](https://medium.com/tensorflow/structural-time-series-modeling-in-tensorflow-probability-344edac24083)

[TF Probability](https://www.tensorflow.org/probability/overview)

[Get started with TF lite](https://www.tensorflow.org/lite/guide/get_started)

### 13-Jun-2019
[TensorFlow Tutorials on YouTube](https://www.youtube.com/playlist?list=PL9Hr9sNUjfsmEu1ZniY0XpHSzl5uihcXZ)

[Coursera Intro to TF](https://www.coursera.org/learn/introduction-tensorflow)

### 6-Jul-2019
#### Ethan Hansen
Finished Coursera Intro to TF

[Edited this to use my BG data](https://github.com/tensorflow/probability/blob/master/tensorflow_probability/examples/jupyter_notebooks/Structural_Time_Series_Modeling_Case_Studies_Atmospheric_CO2_and_Electricity_Demand.ipynb)

[Edited jupyter notebook in colab, minimal success](https://colab.research.google.com/drive/1UrKOlIZ46uekVuCCBUIAscsJgJmApNUS)

A while back I decided to use [Tidepool](https://www.tidepool.org/) to upload and download bg data to and from

It's super easy to download the data from Tidepool: [Instructions](https://support.tidepool.org/article/37-export-your-account-data)

However, Tidepool exports as a .json file, and I just wanted to have a list of float values, so I translated the .json to a .csv file with [this](http://convertcsv.com/json-to-csv.htm)

Then I downloaded that and made this quick Python script to output just the BG values
```
import csv

with open('values.csv') as file:
    csv_reader = csv.reader(file, delimiter=',')
    csv_list = list(csv_reader)
    row = 1
    while row < 5000:
        value = float(csv_list[row][8])
        print("%f,"%value, end='')
        row += 1
```

Thanks to [this](https://stackoverflow.com/questions/32038776/csv-reader-object-is-not-subscriptable) and [this](https://www.afternerd.com/blog/how-to-print-without-a-newline-in-python/) for help with that script

Finally, I looked through all of [this](https://www.tensorflow.org/probability/api_docs/python/tfp/sts) seeing if I can understand any of them after having some hands-on experience

What I still need to do: deal with jumps in data by splitting into multiple data sets, then figure out how to train the same model in tf with multiple data sets

### 14-Jul-2019
#### Ethan Hansen

First: find a way to detect big jumps in the dataset to split into multiple datasets. For now, I'm going to use a set heuristic detecting basically the acceleration of the data. For example, if the delta between one number and the next is -2, and the next delta is +17, that's an issue. However, if the delta between one number and the next is -2 and the next is -6, that makes sense. So if the absolute value of the change in the delta is under 10, I think that's okay.

I was able to successfully find places where the data didn't jump, but the runs were a smaller and further apart than I thought they would be. In a database of 14782 blood glucose readings, there were 2671 jumps in the data, and in between those jumps there were 430 'runs' of > 6 blood glucose values in a row. That significantly reduces the amount of usable data. I then tried to fill in the smaller holes in the data ( < 1 hour ) using just linear interpolation. However, I ran into issues with the interpolated data not saving to the list of data. Not sure what is going on there.

### 10-Aug-2019
#### Ethan Hansen
Realizing that classification is a problem I understand much better than time series analysis and seems to be easier to solve, I decided to try to classify sets of blood glucose measurements into three categories: 0 - will lead to a low in 30 minutes, 1 - will lead to a good blood glucose in 30 minutes, and 2 - will lead to a high blood glucose in 30 minutes. Guess what. It worked!  
[Everything is in this Google Colab notebook](https://colab.research.google.com/drive/1xRFu-E1UQJg0pKQy6YhLy-xbRFco41ME)  
Running `model.evaluate` it appeared to have a 100% accuracy rate with only a single hidden layer and 16 densely connected neurons. However, I was a bit skeptical, so I put in some more data, which it got 5/6 correct on. I continued to try different number of layers and neurons, and all of that information is down at the bottom of the notebook. Finally, I found a version that got all of my test questions correct! A two-layer NN with the first layer being 64 neurons and the second being 32 trained for 500 epochs did the trick. It most likely would have done it for less than 500 epoch, but I haven't implemented callbacks yet.

SNTD: At the bottom of [this page](https://keras.io/getting-started/sequential-model-guide/) it said something about "1-dimensional convolutions", which is definitely something I need to look into more. I am also going to continue to give the model more info to solve the problem better, like total carbs eaten throughout the last hour and total insulin given. I also need to implement callbacks and find out if I can `model.train` multiple times.

### 15-Sep-2019
#### Ethan Hansen
Today I started trying to make an LSTM model to classify 30 minutes in the future. For now I am still trying to classify because that is an easier task than predicting the actual value. The first sub-task was reverse-engineering another classification LSTM. That was easier said than done because most LSTM classifiers are used to classify texts like the IMDB dataset. However, it turns out [the guide](https://keras.io/getting-started/sequential-model-guide/) I linked to previously was pretty close to what I wanted, I just had to figure out that I needed to change it from binary to multi-class, and once I did that I needed to change the loss. There were other errors to figure out, but now it is "working" in that it gives no errors. It does, however only have an accuracy of ~69% because no matter what the data is, it always predicts the exact same thing. You can see this in the test the model section when we `model.predict()`. At this point I am exhausted and need to sleep, so that sounds like a problem for future me.

SNTD: I will need to poke around to find ways to make it actually work. I also would like to try out the 1-d convolutions.

### 8-Oct-2019
#### Ethan Hansen
I'll be honest, I got stuck, which is why there weren't updates for a while. So I asked what I was doing wrong, [so I asked Reddit](https://www.reddit.com/r/MLQuestions/comments/deu9dy/triclass_classification_with_lstm_kerastf/?utm_source=share&utm_medium=web2x). The first answer worked perfectly, so I'm glad I asked. The accuracy isn't great, only about 82%, so I will work on getting that higher by playing with some values and the architecture of the LSTM model.

SNTD: Increase accuracy of LSTM. Try 1-d convolutions on the data.