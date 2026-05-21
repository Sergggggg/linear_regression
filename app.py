from __future__ import annotations
import streamlit as st
from joblib import load
import numpy as np
from numpy.typing import ArrayLike
import matplotlib.pyplot as plt

def load_and_predict(X: ArrayLike, filename: str = "linear_regression_model.joblib") -> ArrayLike:
    """
    Deserialize and load the regression model and use it to predict on user provided data.

    This function takes a file name 'filename' that has a default value.
    It uses Joblib 'load' to load the model using the provided file name.
    When the model is loaded, call its `predict` method on provied data.

    Args:
        X (array-like): User provided data used for prediction.
        filename (str): Name of the file that is used to store the model.

    Returns:
        np.ndarray: Predicted value.
    """
    
    # TODO: your code here

    model = load(filename)
    data = np.array(X)

    return model.predict(data)

# This is a helper function. No need to edit it
def _index_of_closest(X: ArrayLike, k: float) -> int:
    """
    This function takes an array-like object `X` and a float `k`, and returns the index of the 
    element in `X` that is closest to `k`. The function first converts `X` into a NumPy array 
    (if it isn't one already) to ensure compatibility with NumPy operations. It then calculates 
    the absolute difference between each element in `X` and `k`, identifies the minimum value 
    among these differences, and returns the index of this minimum difference.

    Args:
        X (ArrayLike): An array-like object containing numerical data. It can be a list, tuple, 
      or any object that can be converted to a NumPy array.
        k (float): The target value to which the closest element in `X` is sought.

    Returns:
        int: The index of the element in `X` that is closest to the value `k`.
    Returns:
        int: Index for the closest value to k in X.
    Finds the index of the element in `X` that is closest to the value `k`.

    """
    X = np.asarray(X)
    idx = (np.abs(X - k)).argmin()
    return idx


def visualize_difference(input_feature: float, prediction: ArrayLike):
    """
    Deserialize and load the initial datasets. Calculate the difference between actual data
    in the 'y' dataset and the predicted value for a given 'input_feature'.

    Visualize the difference by plotting the entire 'X' & 'y' as a Scatter plot. Then add
    a blue dot that represents the actual target value, and a red dot that represents the predicted target value for the given 'input_feature'.
    Add a dashed line connects these points, highlighting the difference between them, which is annotated on the plot.

    Args:
        input_feature (float): User provided data used for prediction.
        prediction (array-like): Predicted value.

    """
    
    X_filename = "X.joblib"
    y_filename = "y.joblib"

    # Load the X and y datasets
    X = load(X_filename)
    y = load(y_filename)

    # actual_target = y[_index_of_closest(X, input_feature)]
    actual_target = _index_of_closest(X, input_feature)

    # Calculate difference
    difference = actual_target - prediction

    # Visualization plot
    fig, ax = plt.subplots(figsize=(10, 6))
     # Plot the entire dataset (X, y) as grey dots to visualize the data distribution.
    ax.scatter(X, y, color='dimgray', alpha=1, label='Dataset')

    x_input = float(np.array(input_feature).ravel()[0])
    x_actual = float(np.array(X)[actual_target].ravel()[0])
    y_pred = float(np.array(prediction).ravel()[0])
    y_actual = float(np.array(y)[actual_target].ravel()[0])

   # Line between target and predict data    
    ax.plot([x_input, x_actual], [y_pred, y_actual], 
            color='black', linestyle='-', linewidth=1)

    # Plot the actual target value for a specific input feature as a blue dot.
    ax.scatter(x_actual, y_actual, color='blue', s=100, label='Actual Target', zorder=5)

    # Plot the predicted target value for the same input feature as a red dot.
    ax.scatter(x_input, y_pred, color='red', s=100, label='Predicted Target', zorder=5)

    # Display a legend on the plot to label the different scatter points (dataset, actual target, predicted target).
    plt.legend()
    # Set the title of the plot, describing what is being visualized.
    plt.title('Prediction vs Actual Target')
    # Set the label for the x-axis to 'Feature', indicating that the x-axis represents the input features.
    plt.xlabel('Target')
    # Set the label for the y-axis to 'Target', indicating that the y-axis represents the target values (actual or predicted).
    plt.ylabel('Feature')
    # Enable a grid on the plot to improve readability.
    plt.grid(True)
    # Draw a dashed line ('k--' for black dashed line) between the actual and predicted target values to visually represent the difference.
    plt.show()

    # Annotate the plot with the difference between the actual and predicted target values, positioned halfway between them and offset slightly for visibility.
    plt.annotate(f'Difference = {difference}', xy=(2, 24), xytext=(0, -25), fontsize=14)
    st.pyplot(fig)



def create_streamlit_app():
    """
    Creates a Streamlit web application for making predictions with a simple regression model.

    This function sets up a Streamlit app with a user interface for inputting a single feature 
    value and making predictions using a pre-trained regression model. The app includes:
    
    - A title displayed at the top of the app.
    - A slider for the user to select an input feature value within a specified range (-3.0 to 3.0).
    - A "Predict value" button that, when clicked, triggers the prediction process.
    - Upon clicking the "Predict value" button, the function:
        - Calls `load_and_predict`, passing the selected feature as input, to load the regression model 
          and make a prediction.
        - Displays the prediction result on the app.
        - Calls `visualize_difference`, passing the input feature and the prediction result, 
          to visualize the difference between the predicted value and the actual value in the original dataset.

    Note: This function does not return any value. It directly manipulates the Streamlit app's UI by 
    writing content and rendering UI elements.
    """

# Streamlit app header
st.header("Simple Regression model prediction!")

# User input for new prediction using a slider
col1, = st.columns(1) 
with col1:
    sepal_w = st.slider('Input Feature for Prediction', 1.0, 10.0, 0.5)

# st.text('')

   # Button to make a prediction
if st.button("Predict value!"):
    # Use the predict function with the user inputs
    input_data = np.array([[sepal_w]])
    # Call load_and_predict functions
    prediction = load_and_predict(input_data)
    # Display the prediction
    st.success(f"The predicted value is: {prediction[0]}")
    # Call visualize_difference to display a plot visualizing the difference between actual and perdicted value
    visualize_difference(input_data, prediction[0])


if __name__ == '__main__':
    create_streamlit_app()