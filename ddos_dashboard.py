import requests
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import datetime

app = dash.Dash(__name__)

app.layout = html.Div([
    html.H1("DDoS Attack Detection Dashboard", style={'textAlign': 'center'}),
    dcc.Graph(id='attack-graph'),
    dcc.Interval(
        id='interval-component',
        interval=2*1000,  # Update every 2 seconds
        n_intervals=0
    )
])

# Store historical data
attack_data = {
    'fog-node-1': {'times': [], 'counts': []},
    'fog-node-2': {'times': [], 'counts': []},
    'fog-node-3': {'times': [], 'counts': []}
}

@app.callback(
    Output('attack-graph', 'figure'),
    [Input('interval-component', 'n_intervals')]
)
def update_graph(n):
    # Query Prometheus for attack counts
    response = requests.get('http://localhost:9090/api/v1/query', 
                          params={'query': 'ddos_attacks_detected_total'})
    data = response.json()
    
    current_time = datetime.datetime.now()
    
    # Update data for each fog node
    for result in data['data']['result']:
        node = result['metric']['fog_node']
        count = int(float(result['value'][1]))
        
        attack_data[node]['times'].append(current_time)
        attack_data[node]['counts'].append(count)
        
        # Keep only last 50 data points
        if len(attack_data[node]['times']) > 50:
            attack_data[node]['times'] = attack_data[node]['times'][-50:]
            attack_data[node]['counts'] = attack_data[node]['counts'][-50:]
    
    # Create the figure
    fig = make_subplots(rows=1, cols=1)
    
    # Add a trace for each fog node
    for node in attack_data:
        fig.add_trace(
            go.Scatter(
                x=attack_data[node]['times'],
                y=attack_data[node]['counts'],
                mode='lines+markers',
                name=node
            )
        )
    
    # Update layout
    fig.update_layout(
        title='DDoS Attacks Detected (Last 50 Updates)',
        xaxis_title='Time',
        yaxis_title='Attack Count',
        showlegend=True,
        height=600
    )
    
    return fig

if __name__ == '__main__':
    app.run(debug=True, port=8050)