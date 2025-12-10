"""
Frontier Market Selection Analysis
Interactive Dashboard for Black Swift Group

Author: Muchiri Kahwai
December 2025

To run:
    pip install streamlit yfinance pandas numpy plotly
    streamlit run frontier_dashboard.py
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title="Frontier Market Analysis | Black Swift Group",
    page_icon="🦅",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =============================================================================
# CUSTOM CSS - FORMAL STYLING
# =============================================================================

st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #fafbfc;
    }
    
    /* Header styling */
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0;
        font-family: 'Georgia', serif;
    }
    
    .company-name {
        font-size: 1rem;
        font-weight: 600;
        color: #1e40af;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 5px;
    }
    
    .sub-header {
        font-size: 1.1rem;
        color: #475569;
        margin-top: 5px;
        font-style: italic;
    }
    
    .author-line {
        font-size: 0.9rem;
        color: #64748b;
        margin-top: 10px;
    }
    
    /* Metric cards */
    .metric-container {
        background: white;
        padding: 20px;
        border-radius: 8px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.1);
    }
    
    /* Insight boxes */
    .insight-box {
        background: #f8fafc;
        border-left: 4px solid #1e40af;
        padding: 20px;
        margin: 15px 0;
        border-radius: 0 8px 8px 0;
        font-size: 1rem;
        line-height: 1.6;
    }
    
    .insight-box-warning {
        background: #fffbeb;
        border-left: 4px solid #f59e0b;
        padding: 20px;
        margin: 15px 0;
        border-radius: 0 8px 8px 0;
    }
    
    .insight-box-success {
        background: #f0fdf4;
        border-left: 4px solid #22c55e;
        padding: 20px;
        margin: 15px 0;
        border-radius: 0 8px 8px 0;
    }
    
    /* Finding cards */
    .finding-card {
        background: white;
        padding: 25px;
        border-radius: 10px;
        border: 1px solid #e2e8f0;
        margin: 15px 0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    
    .finding-number {
        font-size: 3rem;
        font-weight: 700;
        color: #1e40af;
        line-height: 1;
    }
    
    .finding-title {
        font-size: 1.3rem;
        font-weight: 600;
        color: #0f172a;
        margin: 10px 0;
    }
    
    .finding-text {
        font-size: 1rem;
        color: #475569;
        line-height: 1.6;
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        color: #0f172a;
        border-bottom: 2px solid #1e40af;
        padding-bottom: 10px;
        margin: 30px 0 20px 0;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        color: #64748b;
        font-size: 0.85rem;
        padding: 30px 0;
        border-top: 1px solid #e2e8f0;
        margin-top: 50px;
    }
    
    /* Tables */
    .dataframe {
        font-size: 0.9rem;
    }
    
    /* Positive/Negative values */
    .positive { color: #16a34a; font-weight: 600; }
    .negative { color: #dc2626; font-weight: 600; }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# =============================================================================
# DATA LOADING
# =============================================================================

@st.cache_data(ttl=3600)
def load_data():
    """Load ETF data from Yahoo Finance"""
    
    etfs = {
        # Benchmarks
        'SPY': 'S&P 500 (US)',
        'EFA': 'Developed Int\'l',
        'EEM': 'Emerging Markets',
        'FM': 'Frontier Markets',
        
        # Frontier & EM Countries
        'ARGT': 'Argentina',
        'VNM': 'Vietnam',
        'EWZ': 'Brazil',
        'TUR': 'Turkey',
        'KSA': 'Saudi Arabia',
        'UAE': 'UAE',
        'QAT': 'Qatar',
        'EWW': 'Mexico',
        'EWT': 'Taiwan',
        'EWY': 'South Korea',
        'INDA': 'India',
        'MCHI': 'China',
        'THD': 'Thailand',
        'EPOL': 'Poland',
        'ECH': 'Chile',
        
        # Alternatives
        'GLD': 'Gold',
    }
    
    start_date = "2019-01-01"
    end_date = datetime.today().strftime('%Y-%m-%d')
    
    data_frames = []
    successful = {}
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, (ticker, name) in enumerate(etfs.items()):
        status_text.text(f"Loading {ticker} ({name})...")
        try:
            df = yf.download(ticker, start=start_date, end=end_date, 
                           progress=False, auto_adjust=True)
            if len(df) > 0:
                close_series = df['Close'].copy()
                close_series.name = ticker
                data_frames.append(close_series)
                successful[ticker] = name
        except:
            pass
        progress_bar.progress((i + 1) / len(etfs))
    
    progress_bar.empty()
    status_text.empty()
    
    data = pd.concat(data_frames, axis=1)
    data = data.dropna()
    
    return data, successful

def calculate_metrics(returns_series, returns_df):
    """Calculate key metrics for a return series"""
    cumulative = (1 + returns_series).cumprod()
    total_return = (cumulative.iloc[-1] - 1) * 100
    
    trading_days = len(returns_series)
    years = trading_days / 252
    ann_return = ((1 + total_return/100) ** (1/years) - 1) * 100
    ann_vol = returns_series.std() * np.sqrt(252) * 100
    
    sharpe = (ann_return/100 - 0.04) / (ann_vol/100) if ann_vol > 0 else 0
    
    peak = cumulative.expanding(min_periods=1).max()
    drawdown = (cumulative - peak) / peak
    max_dd = drawdown.min() * 100
    
    corr_spy = returns_series.corr(returns_df['SPY']) if 'SPY' in returns_df.columns else np.nan
    
    # Calculate additional metrics
    sortino = (ann_return/100 - 0.04) / (returns_series[returns_series < 0].std() * np.sqrt(252)) if len(returns_series[returns_series < 0]) > 0 else 0
    
    # Win rate
    win_rate = (returns_series > 0).sum() / len(returns_series) * 100
    
    # Best/Worst days
    best_day = returns_series.max() * 100
    worst_day = returns_series.min() * 100
    
    return {
        'total_return': total_return,
        'ann_return': ann_return,
        'ann_vol': ann_vol,
        'sharpe': sharpe,
        'sortino': sortino,
        'max_dd': max_dd,
        'corr_spy': corr_spy,
        'cumulative': cumulative,
        'win_rate': win_rate,
        'best_day': best_day,
        'worst_day': worst_day,
        'drawdown_series': drawdown
    }

# =============================================================================
# HEADER
# =============================================================================

def render_header():
    col1, col2, col3 = st.columns([1, 4, 1])
    
    with col2:
        st.markdown('<p class="company-name">Black Swift Group</p>', unsafe_allow_html=True)
        st.markdown('<p class="main-header">Frontier Market Selection Analysis</p>', unsafe_allow_html=True)
        st.markdown('<p class="sub-header">Why Country Choice Drives Returns in Emerging & Frontier Markets</p>', unsafe_allow_html=True)
        st.markdown('<p class="author-line">Prepared by Muchiri Kahwai | December 2025</p>', unsafe_allow_html=True)
    
    st.markdown("---")

# =============================================================================
# EXECUTIVE SUMMARY PAGE
# =============================================================================

def render_executive_summary(summary_df, all_metrics, frontier_df, returns):
    st.markdown('<p class="section-header">Executive Summary</p>', unsafe_allow_html=True)
    
    # Key numbers
    if len(frontier_df) > 0:
        best = frontier_df.iloc[0]
        worst = frontier_df.iloc[-1]
        spread = best['Total Return (%)'] - worst['Total Return (%)']
        fm_return = summary_df[summary_df['Ticker'] == 'FM']['Total Return (%)'].values[0] if 'FM' in summary_df['Ticker'].values else 0
        spy_return = summary_df[summary_df['Ticker'] == 'SPY']['Total Return (%)'].values[0] if 'SPY' in summary_df['Ticker'].values else 0
        
        # Metrics row
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                label="Best Performer",
                value=f"{best['Total Return (%)']:.0f}%",
                delta=f"{best['Ticker']} ({best['Name']})"
            )
        
        with col2:
            st.metric(
                label="Worst Performer", 
                value=f"{worst['Total Return (%)']:.0f}%",
                delta=f"{worst['Ticker']} ({worst['Name']})"
            )
        
        with col3:
            st.metric(
                label="Selection Spread",
                value=f"{spread:.0f}%",
                delta="Best - Worst"
            )
        
        with col4:
            st.metric(
                label="Passive Frontier (FM)",
                value=f"{fm_return:.0f}%",
                delta=f"{fm_return - spy_return:.0f}% vs S&P 500"
            )
        
        st.markdown("")
        
        # Key insight
        st.markdown(f"""
        <div class="insight-box">
        <strong>The Core Finding:</strong> Over the analysis period, the difference between the best-performing 
        frontier/emerging market ({best['Ticker']}: +{best['Total Return (%)']:.0f}%) and the worst-performing 
        ({worst['Ticker']}: {worst['Total Return (%)']:.0f}%) was <strong>{spread:.0f} percentage points</strong>. 
        Meanwhile, passive frontier exposure (FM ETF) returned just {fm_return:.0f}%. 
        This dispersion demonstrates that <strong>active country selection is critical</strong> in frontier markets—
        passive exposure averages winners with losers, leaving significant alpha on the table.
        </div>
        """, unsafe_allow_html=True)

# =============================================================================
# KEY FINDINGS PAGE
# =============================================================================

def render_findings(summary_df, all_metrics, frontier_df, returns):
    st.markdown('<p class="section-header">Key Findings</p>', unsafe_allow_html=True)
    
    if len(frontier_df) > 0:
        best = frontier_df.iloc[0]
        worst = frontier_df.iloc[-1]
        spread = best['Total Return (%)'] - worst['Total Return (%)']
        fm_return = summary_df[summary_df['Ticker'] == 'FM']['Total Return (%)'].values[0] if 'FM' in summary_df['Ticker'].values else 0
        
        # Finding 1
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown(f"""
            <div class="finding-card">
                <div class="finding-number">01</div>
                <div class="finding-title">Massive Return Dispersion</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class="finding-card">
                <div class="finding-text">
                The spread between the best and worst frontier/emerging market over the analysis period 
                was <strong>{spread:.0f} percentage points</strong>. This is not a marginal difference—it represents 
                the difference between exceptional wealth creation and significant capital destruction.
                <br><br>
                <strong>Best:</strong> {best['Ticker']} ({best['Name']}) returned {best['Total Return (%)']:.1f}%<br>
                <strong>Worst:</strong> {worst['Ticker']} ({worst['Name']}) returned {worst['Total Return (%)']:.1f}%
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Finding 2
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown(f"""
            <div class="finding-card">
                <div class="finding-number">02</div>
                <div class="finding-title">Passive Exposure Underperforms</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            alpha_left = best['Total Return (%)'] - fm_return
            st.markdown(f"""
            <div class="finding-card">
                <div class="finding-text">
                The iShares Frontier 100 ETF (FM), which provides passive, diversified exposure to frontier markets, 
                returned just <strong>{fm_return:.1f}%</strong> over the period. By averaging across all frontier markets, 
                passive exposure dilutes the winners with the losers.
                <br><br>
                An investor who selected the top-performing country instead of passive FM would have captured 
                an additional <strong>{alpha_left:.0f} percentage points</strong> of return.
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Finding 3
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown(f"""
            <div class="finding-card">
                <div class="finding-number">03</div>
                <div class="finding-title">Correlation Varies Significantly</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            # Get correlation data
            low_corr = summary_df.nsmallest(3, 'Corr to SPY')
            high_corr = summary_df.nlargest(3, 'Corr to SPY')
            
            st.markdown(f"""
            <div class="finding-card">
                <div class="finding-text">
                Not all frontier markets provide equal diversification benefits. Correlation to the S&P 500 
                ranges significantly across countries.
                <br><br>
                <strong>Lowest Correlation (Best Diversifiers):</strong><br>
                {', '.join([f"{row['Ticker']} ({row['Corr to SPY']:.2f})" for _, row in low_corr.iterrows()])}
                <br><br>
                <strong>Highest Correlation:</strong><br>
                {', '.join([f"{row['Ticker']} ({row['Corr to SPY']:.2f})" for _, row in high_corr.iterrows()])}
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Finding 4
        col1, col2 = st.columns([1, 2])
        with col1:
            st.markdown(f"""
            <div class="finding-card">
                <div class="finding-number">04</div>
                <div class="finding-title">Risk-Adjusted Returns Differ</div>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            best_sharpe = summary_df.nlargest(3, 'Sharpe')
            worst_sharpe = summary_df.nsmallest(3, 'Sharpe')
            
            st.markdown(f"""
            <div class="finding-card">
                <div class="finding-text">
                High returns don't always mean high risk-adjusted returns. Some markets offer better 
                compensation for risk than others.
                <br><br>
                <strong>Best Risk-Adjusted (Sharpe Ratio):</strong><br>
                {', '.join([f"{row['Ticker']} ({row['Sharpe']:.2f})" for _, row in best_sharpe.iterrows()])}
                <br><br>
                <strong>Worst Risk-Adjusted:</strong><br>
                {', '.join([f"{row['Ticker']} ({row['Sharpe']:.2f})" for _, row in worst_sharpe.iterrows()])}
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Conclusion box
        st.markdown(f"""
        <div class="insight-box-success">
        <strong>Investment Implication:</strong> Frontier and emerging markets should not be treated as a 
        single homogeneous asset class. The data clearly shows that country selection drives the majority 
        of returns. A disciplined approach to identifying attractive country-specific opportunities—based on 
        fundamentals, valuations, and macro conditions—can generate significant alpha over passive exposure.
        </div>
        """, unsafe_allow_html=True)

# =============================================================================
# PERFORMANCE ANALYSIS PAGE
# =============================================================================

def render_performance(summary_df, all_metrics, returns, etf_names):
    st.markdown('<p class="section-header">Performance Analysis</p>', unsafe_allow_html=True)
    
    # Performance table
    st.markdown("#### Complete Performance Ranking")
    
    # Format the dataframe for display
    display_df = summary_df.copy()
    display_df = display_df.round({
        'Total Return (%)': 1,
        'Ann. Return (%)': 1,
        'Ann. Vol (%)': 1,
        'Sharpe': 2,
        'Max DD (%)': 1,
        'Corr to SPY': 2
    })
    
    st.dataframe(display_df, use_container_width=True, height=400)
    
    # Charts row
    col1, col2 = st.columns(2)
    
    with col1:
        # Bar chart - Total Returns
        fig = px.bar(
            summary_df.head(15),
            x='Ticker',
            y='Total Return (%)',
            color='Total Return (%)',
            color_continuous_scale=['#dc2626', '#fbbf24', '#22c55e'],
            title='Total Returns by Country (Top 15)'
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Bar chart - Sharpe Ratios
        sharpe_sorted = summary_df.sort_values('Sharpe', ascending=False).head(15)
        fig = px.bar(
            sharpe_sorted,
            x='Ticker',
            y='Sharpe',
            color='Sharpe',
            color_continuous_scale=['#dc2626', '#fbbf24', '#22c55e'],
            title='Risk-Adjusted Returns (Sharpe Ratio, Top 15)'
        )
        fig.update_layout(height=400, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    # Cumulative returns chart
    st.markdown("#### Cumulative Returns Comparison")
    
    default_tickers = ['SPY', 'ARGT', 'VNM', 'FM', 'EEM', 'INDA', 'GLD']
    default_tickers = [t for t in default_tickers if t in returns.columns]
    
    selected = st.multiselect(
        "Select countries to compare:",
        options=list(returns.columns),
        default=default_tickers
    )
    
    if selected:
        fig = go.Figure()
        colors = px.colors.qualitative.Set1
        
        for i, ticker in enumerate(selected):
            cumulative = (1 + returns[ticker]).cumprod()
            fig.add_trace(go.Scatter(
                x=cumulative.index,
                y=cumulative.values,
                mode='lines',
                name=f"{ticker} ({etf_names.get(ticker, ticker)})",
                line=dict(width=2, color=colors[i % len(colors)])
            ))
        
        fig.add_hline(y=1, line_dash="dash", line_color="gray", opacity=0.5)
        fig.update_layout(
            title="Growth of $1 Investment",
            xaxis_title="Date",
            yaxis_title="Portfolio Value ($)",
            height=500,
            hovermode='x unified',
            legend=dict(orientation="h", yanchor="bottom", y=1.02)
        )
        st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# RISK ANALYSIS PAGE
# =============================================================================

def render_risk_analysis(summary_df, all_metrics, returns, etf_names):
    st.markdown('<p class="section-header">Risk Analysis</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Risk-Return Scatter
        st.markdown("#### Risk vs Return")
        
        scatter_data = summary_df.copy()
        scatter_data['Category'] = scatter_data['Ticker'].apply(
            lambda x: 'US Benchmark' if x == 'SPY'
            else 'Developed' if x == 'EFA'
            else 'Broad EM/Frontier' if x in ['EEM', 'FM']
            else 'Alternative' if x == 'GLD'
            else 'Country ETF'
        )
        
        fig = px.scatter(
            scatter_data,
            x='Ann. Vol (%)',
            y='Total Return (%)',
            color='Category',
            size=abs(scatter_data['Total Return (%)']) + 20,
            hover_name='Ticker',
            hover_data=['Name', 'Sharpe', 'Max DD (%)'],
            color_discrete_map={
                'US Benchmark': '#1e40af',
                'Developed': '#6366f1',
                'Broad EM/Frontier': '#22c55e',
                'Alternative': '#f59e0b',
                'Country ETF': '#64748b'
            }
        )
        fig.add_hline(y=0, line_dash="dash", line_color="gray", opacity=0.5)
        fig.update_layout(height=450)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Drawdown comparison
        st.markdown("#### Maximum Drawdowns")
        
        dd_sorted = summary_df.sort_values('Max DD (%)').head(15)
        fig = px.bar(
            dd_sorted,
            x='Max DD (%)',
            y='Ticker',
            orientation='h',
            color='Max DD (%)',
            color_continuous_scale='Reds_r',
            title='Maximum Drawdown by Country'
        )
        fig.update_layout(height=450, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    # Drawdown over time
    st.markdown("#### Drawdown Over Time")
    
    selected_dd = st.multiselect(
        "Select countries for drawdown analysis:",
        options=list(returns.columns),
        default=['SPY', 'ARGT', 'FM', 'EEM'][:4],
        key='dd_select'
    )
    
    if selected_dd:
        fig = go.Figure()
        colors = ['#1e40af', '#dc2626', '#22c55e', '#f59e0b', '#8b5cf6']
        
        for i, ticker in enumerate(selected_dd):
            dd_series = all_metrics[ticker]['drawdown_series'] * 100
            fig.add_trace(go.Scatter(
                x=dd_series.index,
                y=dd_series.values,
                fill='tozeroy',
                name=ticker,
                line=dict(width=1, color=colors[i % len(colors)])
            ))
        
        fig.update_layout(
            title="Drawdowns Over Time",
            yaxis_title="Drawdown (%)",
            height=400,
            hovermode='x unified'
        )
        st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# CORRELATION ANALYSIS PAGE
# =============================================================================

def render_correlations(summary_df, returns, etf_names):
    st.markdown('<p class="section-header">Correlation & Diversification Analysis</p>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Correlation to S&P 500")
        
        corr_sorted = summary_df.sort_values('Corr to SPY')
        
        fig = px.bar(
            corr_sorted,
            x='Corr to SPY',
            y='Ticker',
            orientation='h',
            color='Corr to SPY',
            color_continuous_scale='RdYlGn_r',
            title='Correlation to S&P 500 (Lower = Better Diversification)'
        )
        fig.update_layout(height=500, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("#### Correlation Matrix")
        
        default_heatmap = ['SPY', 'EFA', 'FM', 'EEM', 'ARGT', 'VNM', 'INDA', 'GLD']
        default_heatmap = [t for t in default_heatmap if t in returns.columns]
        
        heatmap_tickers = st.multiselect(
            "Select countries for correlation matrix:",
            options=list(returns.columns),
            default=default_heatmap,
            key='heatmap_select'
        )
        
        if heatmap_tickers:
            corr_matrix = returns[heatmap_tickers].corr()
            
            fig = px.imshow(
                corr_matrix,
                text_auto='.2f',
                color_continuous_scale='RdYlGn',
                aspect='auto',
                title='Correlation Matrix'
            )
            fig.update_layout(height=450)
            st.plotly_chart(fig, use_container_width=True)
    
    # Diversification insight
    st.markdown("""
    <div class="insight-box">
    <strong>Diversification Insight:</strong> Gold (GLD) offers the lowest correlation to the S&P 500, 
    followed by select frontier markets. Interestingly, the broad Frontier Markets ETF (FM) often has 
    lower correlation than the broad Emerging Markets ETF (EEM), suggesting frontier markets may offer 
    superior diversification benefits—if selected carefully.
    </div>
    """, unsafe_allow_html=True)

# =============================================================================
# PORTFOLIO BUILDER PAGE
# =============================================================================

def render_portfolio_builder(summary_df, all_metrics, returns, frontier_df, etf_names):
    st.markdown('<p class="section-header">Portfolio Builder</p>', unsafe_allow_html=True)
    
    st.markdown("Build and compare custom portfolio allocations.")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.markdown("#### Allocation")
        
        spy_weight = st.slider("S&P 500 (SPY)", 0, 100, 60, 5)
        remaining = 100 - spy_weight
        
        st.markdown(f"**Remaining to allocate:** {remaining}%")
        
        frontier_tickers = ['ARGT', 'VNM', 'EWZ', 'TUR', 'KSA', 'UAE', 'QAT', 
                          'EWW', 'EWT', 'EWY', 'INDA', 'MCHI', 'THD', 'EPOL', 'ECH', 'FM', 'EEM']
        available = [t for t in frontier_tickers if t in returns.columns]
        
        selected_countries = st.multiselect(
            "Select frontier/EM allocations:",
            options=available,
            default=['ARGT', 'INDA'] if all(t in available for t in ['ARGT', 'INDA']) else available[:2],
            key='portfolio_select'
        )
        
        include_gold = st.checkbox("Include Gold (GLD)", value=True)
        gold_weight = st.slider("Gold allocation (%)", 0, 30, 10, 5) if include_gold else 0
        
        if selected_countries:
            country_total = remaining - gold_weight
            country_weight = country_total / len(selected_countries) if country_total > 0 else 0
            
            st.markdown("---")
            st.markdown("**Portfolio Composition:**")
            st.markdown(f"- SPY: {spy_weight}%")
            if include_gold:
                st.markdown(f"- GLD: {gold_weight}%")
            for country in selected_countries:
                st.markdown(f"- {country}: {country_weight:.1f}%")
    
    with col2:
        if selected_countries:
            # Build portfolio
            weights = {'SPY': spy_weight / 100}
            if include_gold and 'GLD' in returns.columns:
                weights['GLD'] = gold_weight / 100
            
            country_total = (remaining - gold_weight) / 100
            country_weight = country_total / len(selected_countries)
            for country in selected_countries:
                weights[country] = country_weight
            
            # Calculate returns
            port_returns = sum(returns[t] * w for t, w in weights.items() if t in returns.columns)
            port_metrics = calculate_metrics(port_returns, returns)
            
            # Benchmarks
            spy_metrics = all_metrics.get('SPY', {})
            fm_metrics = all_metrics.get('FM', all_metrics.get('EEM', {}))
            
            # Comparison table
            st.markdown("#### Performance Comparison")
            
            comparison = pd.DataFrame({
                'Metric': ['Total Return (%)', 'Ann. Return (%)', 'Ann. Volatility (%)', 
                          'Sharpe Ratio', 'Max Drawdown (%)', 'Win Rate (%)'],
                'Your Portfolio': [
                    f"{port_metrics['total_return']:.1f}",
                    f"{port_metrics['ann_return']:.1f}",
                    f"{port_metrics['ann_vol']:.1f}",
                    f"{port_metrics['sharpe']:.2f}",
                    f"{port_metrics['max_dd']:.1f}",
                    f"{port_metrics['win_rate']:.1f}"
                ],
                'S&P 500 Only': [
                    f"{spy_metrics.get('total_return', 0):.1f}",
                    f"{spy_metrics.get('ann_return', 0):.1f}",
                    f"{spy_metrics.get('ann_vol', 0):.1f}",
                    f"{spy_metrics.get('sharpe', 0):.2f}",
                    f"{spy_metrics.get('max_dd', 0):.1f}",
                    f"{spy_metrics.get('win_rate', 0):.1f}"
                ],
                'Passive Frontier (FM)': [
                    f"{fm_metrics.get('total_return', 0):.1f}",
                    f"{fm_metrics.get('ann_return', 0):.1f}",
                    f"{fm_metrics.get('ann_vol', 0):.1f}",
                    f"{fm_metrics.get('sharpe', 0):.2f}",
                    f"{fm_metrics.get('max_dd', 0):.1f}",
                    f"{fm_metrics.get('win_rate', 0):.1f}"
                ]
            })
            
            st.dataframe(comparison, use_container_width=True, hide_index=True)
            
            # Cumulative chart
            fig = go.Figure()
            
            fig.add_trace(go.Scatter(
                x=port_metrics['cumulative'].index,
                y=port_metrics['cumulative'].values,
                name="Your Portfolio",
                line=dict(width=3, color='#1e40af')
            ))
            
            if spy_metrics:
                fig.add_trace(go.Scatter(
                    x=spy_metrics['cumulative'].index,
                    y=spy_metrics['cumulative'].values,
                    name="S&P 500 Only",
                    line=dict(width=2, color='#64748b', dash='dash')
                ))
            
            if fm_metrics:
                fig.add_trace(go.Scatter(
                    x=fm_metrics['cumulative'].index,
                    y=fm_metrics['cumulative'].values,
                    name="Passive Frontier (FM)",
                    line=dict(width=2, color='#f59e0b', dash='dot')
                ))
            
            fig.add_hline(y=1, line_dash="dash", line_color="gray", opacity=0.3)
            fig.update_layout(
                title="Portfolio Growth Comparison",
                yaxis_title="Growth of $1",
                height=400,
                hovermode='x unified'
            )
            
            st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# MAIN APP
# =============================================================================

def main():
    render_header()
    
    # Load data
    with st.spinner("Loading market data..."):
        data, etf_names = load_data()
    
    returns = data.pct_change().dropna()
    
    # Calculate metrics
    all_metrics = {}
    for ticker in returns.columns:
        all_metrics[ticker] = calculate_metrics(returns[ticker], returns)
    
    # Create summary DataFrame
    summary_data = []
    for ticker in returns.columns:
        m = all_metrics[ticker]
        summary_data.append({
            'Ticker': ticker,
            'Name': etf_names.get(ticker, ticker),
            'Total Return (%)': m['total_return'],
            'Ann. Return (%)': m['ann_return'],
            'Ann. Vol (%)': m['ann_vol'],
            'Sharpe': m['sharpe'],
            'Max DD (%)': m['max_dd'],
            'Corr to SPY': m['corr_spy']
        })
    
    summary_df = pd.DataFrame(summary_data).sort_values('Total Return (%)', ascending=False)
    
    # Frontier subset
    frontier_tickers = ['ARGT', 'VNM', 'EWZ', 'TUR', 'KSA', 'UAE', 'QAT', 
                       'EWW', 'EWT', 'EWY', 'INDA', 'MCHI', 'THD', 'EPOL', 'ECH', 'FM', 'EEM']
    frontier_df = summary_df[summary_df['Ticker'].isin(frontier_tickers)]
    
    # Navigation
    st.sidebar.markdown("## Navigation")
    page = st.sidebar.radio(
        "Select Page:",
        ["Executive Summary", "Key Findings", "Performance Analysis", 
         "Risk Analysis", "Correlations", "Portfolio Builder"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Data Info")
    st.sidebar.markdown(f"**Period:** {data.index[0].strftime('%Y-%m-%d')} to {data.index[-1].strftime('%Y-%m-%d')}")
    st.sidebar.markdown(f"**Countries:** {len(returns.columns)}")
    st.sidebar.markdown(f"**Trading Days:** {len(returns)}")
    
    # Render selected page
    if page == "Executive Summary":
        render_executive_summary(summary_df, all_metrics, frontier_df, returns)
    elif page == "Key Findings":
        render_findings(summary_df, all_metrics, frontier_df, returns)
    elif page == "Performance Analysis":
        render_performance(summary_df, all_metrics, returns, etf_names)
    elif page == "Risk Analysis":
        render_risk_analysis(summary_df, all_metrics, returns, etf_names)
    elif page == "Correlations":
        render_correlations(summary_df, returns, etf_names)
    elif page == "Portfolio Builder":
        render_portfolio_builder(summary_df, all_metrics, returns, frontier_df, etf_names)
    
    # Footer
    st.markdown("""
    <div class="footer">
        <strong>Frontier Market Selection Analysis</strong><br>
        Prepared by Muchiri Kahwai for Black Swift Group<br>
        December 2025 | Data Source: Yahoo Finance
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()