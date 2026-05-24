import numpy as np
import pandas as pd
import holoviews as hv
from holoviews import opts
hv.extension('bokeh')
import scipy.stats as stats
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go



def timestamp_split(df):
    """
    Process the input DataFrame to extract timestamp components and flag anomalies.

    Args:
        df (pd.DataFrame): Input DataFrame containing at least the columns 
            'time_stamp' (datetime-like) and 'status_type_id'.

    Returns:
        pd.DataFrame: Updated DataFrame with the following modifications:
            - Converts 'time_stamp' to datetime format and sets it as the index.
            - Adds a binary 'anomaly' column based on 'status_type_id' 
              (1 if `status_type_id` is not 0, otherwise 0).
            - Extracts 'year', 'month', 'day', 'hour', and 'minute' from 'time_stamp'.
            - Drops the original 'time_stamp' column.
    """
    # Convert 'time_stamp' column to datetime format for easier manipulation.
    df['time_stamp'] = pd.to_datetime(df['time_stamp'])

    # Create a new column 'anomaly', marking 1 for any 'status_type_id' not equal to 0.
    df['anomaly'] = np.where(df['status_type_id'] != 0, 1, df['status_type_id'])

    # Extract timestamp components into separate columns.
    df['year'] = df['time_stamp'].apply(lambda x: x.year)
    df['month'] = df['time_stamp'].apply(lambda x: x.month)
    df['day'] = df['time_stamp'].apply(lambda x: x.day)
    df['hour'] = df['time_stamp'].apply(lambda x: x.hour)
    df['minute'] = df['time_stamp'].apply(lambda x: x.minute)

    # Set 'time_stamp' as the index of the DataFrame for time-series operations.
    df.index = df['time_stamp']

    # Drop the 'time_stamp' column since it is now redundant.
    df.drop(['time_stamp'], axis=1, inplace=True)

    # Return the modified DataFrame.
    return df


def anomalies_in_features_by_ids(df, sensor_list):
    # Initialize plots
    plots = []
    
    for sensor_name in sensor_list:
        # Extract anomalies specific to the sensor 
        anomalies_red = [[ind, sensor_name] for ind, sensor_name in zip(df[df['status_type_id'] == 4].index, 
                                                                 df.loc[df['status_type_id'] == 4, sensor_name])]
        anomalies_orange = [[ind, sensor_name] for ind, sensor_name in zip(df[df['status_type_id'] == 5].index, 
                                                                            df.loc[df['status_type_id'] == 5, sensor_name])]
        anomalies_blue = [[ind, sensor_name] for ind, sensor_name in zip(df[df['status_type_id'] == 1].index, 
                                                                            df.loc[df['status_type_id'] == 1, sensor_name])]
        anomalies_green = [[ind, sensor_name] for ind, sensor_name in zip(df[df['status_type_id'] == 0].index, 
                                                                    df.loc[df['status_type_id'] == 0, sensor_name])]
    
        
        # Create Holoviews objects for the sensor
        plot = (hv.Curve(df[sensor_name], label=sensor_name) *
                 hv.Points(anomalies_red, label="Anomalies (Red)").opts(color='red', size=1) *
                 hv.Points(anomalies_orange, label="Transition (Orange)").opts(color='orange', size=1)*
                 hv.Points(anomalies_blue, label="Derated (Blue)").opts(color='blue', size=1)*
                 hv.Points(anomalies_green, label="Normal (Green)").opts(color='green', size=1)
                ).opts(
                    opts.Curve(xlabel="Time", ylabel=sensor_name, width=2000, height=500, tools=['hover'], show_grid=True, title=sensor_name),
                    opts.Points(legend_position='bottom')
                )
        plots.append(plot)
    
    # Combine all plots into a Layout
    return hv.Layout(plots).cols(1)


def chi2_test(df,sensor_name):
    'hotelling T2 - test for anomaly detection'
    hotelling_df = pd.DataFrame()
    hotelling_df[sensor_name] = df[sensor_name]
    mean = hotelling_df[sensor_name].mean()
    std = hotelling_df[sensor_name].std()
    hotelling_df['anomaly_score'] = [((x - mean)/std) ** 2 for x in hotelling_df[sensor_name]]
    hotelling_df['anomaly_threshold'] = stats.chi2.ppf(q=0.98, df=1)
    hotelling_df['anomaly']  = hotelling_df.apply(lambda x : 1 if x['anomaly_score'] > x['anomaly_threshold'] else 0, axis=1)

    (hv.Curve(hotelling_df['anomaly_score'], label='Anomaly Score') * hv.Curve(hotelling_df['anomaly_threshold'], label='Threshold').opts(color='red', line_dash="dotdash")) \
      .opts(title="Hotelling's T2 - Anomaly Score & Threshold", xlabel="Time", ylabel="Anomaly Score", legend_position='bottom').opts(opts.Curve(width=500, height=500, show_grid=True, tools=['hover']))

    anomalies = [[ind, sensor_name] for ind, sensor_name in zip(hotelling_df[hotelling_df['anomaly']==1].index, hotelling_df.loc[hotelling_df['anomaly']==1,sensor_name])]
    (hv.Curve(hotelling_df[sensor_name], label="Temperature") * hv.Points(anomalies, label="Detected Points").opts(color='red', legend_position='bottom', size=2, title="Hotelling's T2 - Detected Points"))\
    .opts(opts.Curve(xlabel="Time", ylabel="Frequency", width=700, height=400,tools=['hover'],show_grid=True))

    return hotelling_df, anomalies

def plot_boxplot(df, column_names):
    plots = []
    
    for column_name in column_names:
        # Create a box plot for the current column grouped only by status_type_id
        boxplot = hv.BoxWhisker(
            data=df,
            kdims=['status_type_id'],
            vdims=column_name,
            label=f"Box Plot of {column_name} by Status Type ID"
        ).opts(
            xlabel="Status Type ID",
            ylabel=column_name,
            width=500,
            height=500,
            box_fill_color='status_type_id',
            tools=['hover'],
            whisker_color='black',
            show_grid=True
        )
        
        plots.append(boxplot)
    
    return plots

def random_color():
    return "#{:06x}".format(random.randint(0, 0xFFFFFF))

def combined_feature_plot_with_anomaly(df, sensor_list, hotelling_df):
    """
    Generates combined plots of sensor data with detected anomalies for multiple features.
    
    Args:
        df (pd.DataFrame): The DataFrame containing the original sensor data and anomaly information.
        sensor_list (list): A list of sensor names to be visualized and analyzed.
        hotelling_df (pd.DataFrame): The DataFrame containing Hotelling's T2 anomaly detection results, including the calculated anomaly scores and labels.
    
    Returns:
        hv.Layout: A layout object containing the combined plots for each sensor in the sensor_list, with anomalies marked on the graph.
    
    Visualizations:
        - Line plot showing the sensor data over time.
        - Points marking the detected anomalies based on Hotelling's T2 test.
    """
    
    # Anomalies for Power (status_type_id == 1 indicates anomalies)
    anomalies_power = [[ind, power_62_avg] for ind, power_62_avg in zip(df[df['status_type_id'] == 1].index, 
                                                                        df.loc[df['status_type_id'] == 1, 'power_62_avg'])]
    
    # List to store all the plots for different sensors
    combined_plots = []
    
    # Iterate through the list of sensors to create plots for each
    for sensor_name in sensor_list:
        # Identify anomalies based on Hotelling's T2 test results (anomaly == 1)
        anomalies_hotelling = [[ind, sensor_name] for ind, sensor_name in zip(hotelling_df[hotelling_df['anomaly'] == 1].index, 
                                                                                  hotelling_df.loc[hotelling_df['anomaly'] == 1, sensor_name])]
        
        # Generate random colors for the line plot and the anomaly points
        color_curve = random_color()  # Random color for the curve line
        color_points = random_color()  # Random color for the anomaly points
        
        # Create a combined plot for the sensor: Line plot for sensor data and Points for anomalies
        combined_plot = (
            hv.Curve(df[sensor_name], label=f"({sensor_name})").opts(color=color_curve) *
            hv.Points(anomalies_hotelling, label=f"Detected Points ({sensor_name})").opts(color=color_points, size=0.1)
        ).opts(
            xlabel="Time",  # X-axis label: Time
            ylabel="Values",  # Y-axis label: Sensor Values
            width=1200,  # Width of the plot
            height=600,  # Height of the plot
            tools=['hover'],  # Hover tool for more interactivity
            show_grid=True,  # Show grid for better visibility of data
            title=f"Anomalies",  # Title of the plot
            legend_position='bottom'  # Position of the legend
        )
        
        # Add the generated plot for the current sensor to the list of combined plots
        combined_plots.append(combined_plot)
    
    # Combine all sensor plots into a single layout, stacked vertically
    final_plot = hv.Layout(combined_plots).cols(1)
    
    # Return the final combined plot
    return final_plot


def plot_distribution(df, column_names):
    """
    Plots the distribution of specified columns, showing comparisons across different years and status types.
    
    Args:
        df (pd.DataFrame): The DataFrame containing the data, including the 'year' and 'status_type_id' columns.
        column_names (list): A list of column names to plot distributions for.
    
    Returns:
        list: A list of HoloViews plots, one for each column in `column_names`, showing the distribution of values across years and status types.
    
    Visualizations:
        - Distribution plot for each column in `column_names`.
        - Median lines for the years 2022 and 2023.
        - Distribution comparison for each status type (0, 1, 4, 5).
        - Vertical dashed lines at the median values for each group.
    """
    
    plots = []  # List to store the generated plots

    # Iterate through each column specified in the `column_names` list
    for column_name in column_names:
        # Calculate medians for the current column based on different categories (year and status_type_id)
        median_2022 = df.loc[df['year'] == 2022, column_name].median()
        median_2023 = df.loc[df['year'] == 2023, column_name].median()
        median_status_1 = df.loc[df['status_type_id'] == 1, column_name].median()
        median_status_0 = df.loc[df['status_type_id'] == 0, column_name].median()
        median_status_5 = df.loc[df['status_type_id'] == 5, column_name].median()
        median_status_4 = df.loc[df['status_type_id'] == 4, column_name].median()

        # Create the plot comparing distributions for 2022 and 2023
        plot = (
            (
                hv.Distribution(df.loc[df['year'] == 2022, column_name], label='2022') *  # Distribution for 2022
                hv.Distribution(df.loc[df['year'] == 2023, column_name], label='2023') *  # Distribution for 2023
                hv.VLine(median_2022).opts(color='red', line_dash='dashed') *  # Median for 2022
                hv.VLine(median_2023).opts(color='blue', line_dash='dashed')  # Median for 2023
            ).opts(title=f"{column_name} Distribution Across Year") +
            (
                hv.Distribution(df.loc[df['status_type_id'] == 1, column_name], label='1') *  # Distribution for status_type_id = 1
                hv.Distribution(df.loc[df['status_type_id'] == 0, column_name], label='0') *  # Distribution for status_type_id = 0
                hv.Distribution(df.loc[df['status_type_id'] == 5, column_name], label='5') *  # Distribution for status_type_id = 5
                hv.VLine(median_status_1).opts(color='green', line_dash='dashed') *  # Median for status_type_id = 1
                hv.VLine(median_status_0).opts(color='orange', line_dash='dashed') *  # Median for status_type_id = 0
                hv.VLine(median_status_5).opts(color='purple', line_dash='dashed')  # Median for status_type_id = 5
            ).opts(title=f"{column_name} by 'Status_type_id' Distribution") +
            (
                hv.Distribution(df.loc[df['status_type_id'] == 4, column_name], label='4') *  # Distribution for status_type_id = 4
                hv.VLine(median_status_4).opts(color='cyan', line_dash='dashed')  # Median for status_type_id = 4 (failure)
            ).opts(title=f"{column_name} for 'Status_type_id' = 4 (Failure)")
        ).opts(
            opts.Distribution(xlabel=column_name, ylabel="Density", width=500, height=500, tools=['hover'], show_grid=True),
            opts.Layout(legend_position='bottom')  # Position the legend at the bottom
        )

        # Add the generated plot to the list
        plots.append(plot)

    # Return the list of generated plots
    return plots




def perform_tsne_reduction(dataframe):
    # Step 1: Drop non-numeric columns for dimensionality reduction

    temp_data = dataframe.drop(columns=['id','time_stamp','status_type_id'])
    numeric_data = dataframe.select_dtypes(include=['float64', 'int64'])

    # Step 2: Scale the numeric data using MinMaxScaler
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(numeric_data)

    # Step 3: Apply t-SNE for 3D dimensionality reduction
    tsne_model = TSNE(n_components=3, random_state=42)
    reduced_data = tsne_model.fit_transform(scaled_data)

    # Step 4: Create a DataFrame with the reduced dimensions
    reduced_dataframe = pd.DataFrame(reduced_data, columns=['TSNE1', 'TSNE2', 'TSNE3'])

    # Add status_type_id and time_stamp for reference
    reduced_dataframe['status_type_id'] = dataframe['status_type_id'].values
    reduced_dataframe['time_stamp'] = dataframe['time_stamp']

    return reduced_dataframe




def get_updated_df(df):
 
    # Finding errors in the sensor data (sensor_27_avg <= 0.5)
    find_error = df[df['power_62_avg'] <= 0.1]

    # Updating status_type_id to 4 for the corresponding rows
    df.loc[df['id'].isin(find_error['id']), 'status_type_id'] = 4

    # Additional condition: Checking if sensor_27_avg is less than 10% of max value
    threshold = 0.1 * df['sensor_27_avg'].max()
    df.loc[df['sensor_27_avg'] < threshold, 'status_type_id'] = 4

    return df


def drop_zero_and_named_columns(df, drop_columns_list):
    # Drop columns with all zeros
    df = df.loc[:, (df != 0).any(axis=0)]
    
    # Drop columns whose name contains any substring from the drop_columns_list
    for col in drop_columns_list:
        df = df.loc[:, ~df.columns.str.contains(col)]
    
    return df   

def sliding_window_aggregation(data, window_length=6, step_size=3):
    """
    Applies an overlapping sliding window to the input data and computes aggregated statistics 
    for each window, returning the results in a new DataFrame.
    
    Parameters:
    - data (pd.DataFrame): The input DataFrame containing a time-based index and numeric features.
    - window_length (int): The number of rows to include in each sliding window. Default is 6.
    - step_size (int): The number of rows to move the window for each step. Default is 3.
    
    Returns:
    - pd.DataFrame: A DataFrame with the aggregated results for each window.
    """
    # Ensure time_stamp is sorted
    data_sorted = data.sort_values('time_stamp').reset_index(drop=True)
    
    # Create a list to store the results of the sliding window
    aggregated_windows = []
    
    # Apply the sliding window logic
    for start_idx in range(0, len(data_sorted) - window_length + 1, step_size):
        end_idx = start_idx + window_length
        window_data = data_sorted.iloc[start_idx:end_idx].copy()
        
        # Calculate mean for numeric columns (excluding time_stamp and status_type_id)
        numeric_stats = window_data.select_dtypes(include=[np.number]).mean()
        numeric_stats.index = [f"{col}" for col in numeric_stats.index]
        
        # Get the most relevant status_type_id from the window (using priority function)
        status_label = window_data['status_type_id'].iloc[-1]
        
        # Aggregate the results for the window
        aggregated_result = {
            'time_stamp': window_data['time_stamp'].iloc[-1],  # Last time stamp of the window
            **numeric_stats.to_dict(),
            'status_type_id': status_label
        }
        aggregated_windows.append(aggregated_result)
    
    # Convert the list of windowed data into a DataFrame
    windowed_df = pd.DataFrame(aggregated_windows)
    return windowed_df



def get_stratified_samples(df, stratify_col, sample_fraction=0.1):
    """
    Get stratified samples from a DataFrame based on a specified column.

    Parameters:
    - df: pd.DataFrame - Input DataFrame.
    - stratify_col: str - Column to stratify by.
    - sample_fraction: float - Fraction of the data to sample (0 < sample_fraction <= 1).

    Returns:
    - pd.DataFrame - Stratified sample DataFrame.
    """
    # Calculate the sample size
    sample_size = int(len(df) * sample_fraction)

    # Use train_test_split with stratify parameter
    stratified_sample, _ = train_test_split(
    df,
    train_size=sample_size,
    stratify=df[stratify_col],
    random_state=42
    )

    return stratified_sample


def get_equal_samples(df, stratify_col, n_samples_per_group, retain_features=None):
    """
    Get an equal number of samples from each group in the specified column and retain specific features.

    Parameters:
    - df: pd.DataFrame - Input DataFrame.
    - stratify_col: str - Column to stratify by.
    - n_samples_per_group: int - Number of samples to select from each group.
    - retain_features: list - List of features to retain in the final DataFrame.

    Returns:
    - pd.DataFrame - DataFrame with equal samples from each group and selected features.
    """
    groups = df.groupby(stratify_col)
    
    # Get an equal number of samples from each group
    equal_samples = groups.apply(
        lambda group: group.sample(n=n_samples_per_group, random_state=42, replace=False)
    )
    
    # Reset index because groupby adds hierarchical indices
    equal_samples = equal_samples.reset_index(drop=True)
    
    # Retain only the specified features
    if retain_features:
        equal_samples = equal_samples[retain_features]
    
    return equal_samples



def replace_negatives_with_previous_positive(df, columns):
    for col in columns:
        last_positive = None
        for index in range(len(df)):
            value = df.iloc[index][col]  # Direct column access
            if value < 0:
                if last_positive is not None:
                    df.at[index, col] = last_positive  # Replace negative value with last positive
            else:
                last_positive = value  # Update last positive value if current value is positive
    return df


def replace_negatives_with_previous_positive_51(df, columns):
    # Initialize the last positive values for each column
    last_positive_col1 = None
    last_positive_col2 = None

    for col1, col2 in columns:
        for index in range(len(df)):
            value_col1 = df.at[index, col1]  # Access col1 value
            value_col2 = df.at[index, col2]  # Access col2 value

            # Case 2: Only col1 has a negative value
            if value_col1 < 0 and value_col2 >= 0:
                if last_positive_col2 is not None:
                    df.at[index, col1] = last_positive_col2

            # Case 3: Only col2 has a negative value
            elif value_col2 < 0 and value_col1 >= 0:
                if last_positive_col1 is not None:
                    df.at[index, col2] = last_positive_col1

            # Case 1: Both columns have negative values
            elif value_col1 < 0 and value_col2 < 0:
                if last_positive_col1 is not None:
                    df.at[index, col1] = last_positive_col1
                if last_positive_col2 is not None:
                    df.at[index, col2] = last_positive_col2

            # Case 4: Update last positive values for both columns if both are positive
            if value_col1 >= 0:
                last_positive_col1 = value_col1
            if value_col2 >= 0:
                last_positive_col2 = value_col2

    return df

from sklearn.cluster import OPTICS
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go
import numpy as np
import pandas as pd

def optics_clustering_and_visualization(df, min_samples=5, xi=0.05, min_cluster_size=0.05):
    """
    Perform OPTICS clustering on the 3D reduced data (TSNE1, TSNE2, TSNE3) and plot the results in 3D using Plotly.
    
    Parameters:
    - df (pd.DataFrame): Input DataFrame containing the features 'TSNE1', 'TSNE2', and 'TSNE3'.
    - min_samples (int): The number of samples in a neighborhood for a point to be considered as a core point. Default is 5.
    - xi (float): Determines the minimum steepness on the reachability plot that constitutes a cluster boundary. Default is 0.05.
    - min_cluster_size (float): The minimum number of samples in a cluster, expressed as a fraction of the total number of samples. Default is 0.05.
    
    Returns:
    - df (pd.DataFrame): DataFrame with an additional 'cluster' column.
    """
    # Step 1: Extract clustering features
    feature_columns = ['TSNE1', 'TSNE2', 'TSNE3']
    
    # Standardize the features
    scaler = StandardScaler()
    scaled_data = scaler.fit_transform(df[feature_columns])
    
    # Step 2: Apply OPTICS Clustering
    optics_model = OPTICS(min_samples=min_samples, xi=xi, min_cluster_size=min_cluster_size)
    df['cluster_label'] = optics_model.fit_predict(scaled_data)
    
    # Step 3: Create an interactive 3D scatter plot using Plotly
    plot_figure = go.Figure()

    # Add data points for each cluster
    for cluster_label in np.unique(df['cluster_label']):
        cluster_data = df[df['cluster_label'] == cluster_label]
        plot_figure.add_trace(go.Scatter3d(
            x=cluster_data['TSNE1'],
            y=cluster_data['TSNE2'],
            z=cluster_data['TSNE3'],
            mode='markers',
            marker=dict(size=5),
            name=f'Cluster {cluster_label}' if cluster_label != -1 else 'Noise',
            customdata=cluster_data['status_type_id'],  # Pass index as custom data
            hovertemplate=(
                "status_id: %{customdata}<br>"
                "TSNE1: %{x:.2f}<br>"
                "TSNE2: %{y:.2f}<br>"
                "TSNE3: %{z:.2f}<br>"
                "Time stamp: %{meta}"
            ),
            meta=cluster_data.index 
        ))
    
    # Update layout
    plot_figure.update_layout(
        scene=dict(
            xaxis_title='TSNE1',
            yaxis_title='TSNE2',
            zaxis_title='TSNE3'
        ),
        title='OPTICS Clustering Results',
        width=1200,  # Set the width of the plot
        height=800  
    )
    
    # Show the plot
    plot_figure.show()
    
    return df
