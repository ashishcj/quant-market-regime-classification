# **Quantitative Finance Assignment: Market Regime Classification**

This project contains a single Python script (assignment.py) that performs a complete analysis of market regimes based on historical NIFTY and VIX data. It addresses all three questions from the assignment, including feature engineering, model training, and predictive analysis.

## **Prerequisites**

* Python 3.8 or newer  
* The required Python libraries are listed in requirements.txt.

## **How to Run the Script**

### **1\. Setup the Environment**

It is highly recommended to use a virtual environment to avoid conflicts with other projects.

\# Create a new virtual environment  
python \-m venv quant\_env

\# Activate the virtual environment  
\# On Windows:  
quant\_env\\Scripts\\activate  
\# On macOS/Linux:  
source quant\_env/bin/activate

### **2\. Install Dependencies**

Install all the required libraries using the requirements.txt file.

pip install \-r requirements.txt

### **3\. Place Data Files**

Ensure the following data files are in the **same directory** as the assignment.py script:

* NIFTY.csv  
* VIX.csv

### **4\. Execute the Script**

Run the script from your terminal.

python assignment.py

### **5\. View the Outputs**

The script will print all the required deliverables to the console in a structured format, including:

* Data loading status  
* Feature tables and prediction samples for Questions 1 & 2\.  
* Classification reports.  
* Justification of features.  
* Analysis and discussion for Question 3\.

Additionally, **two plots** for the confusion matrices will be generated and displayed on your screen when the script runs. You may need to close the first plot window to see the second one.