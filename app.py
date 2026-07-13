import streamlit as st
import numpy as np
import joblib
import matplotlib.pyplot as plt
import pandas as pd

# Load the trained model
@st.cache_resource
def load_model():
    try:
        model = joblib.load("best_model.pkl")
        return model
    except:
        return None

def main():
    st.set_page_config(page_title="Carbon Footprint Guided Crop Selection", page_icon="🌱", layout="wide")

    st.title("🌍 Carbon Footprint Guided Crop Selection")
    st.markdown("**Using Machine Learning for Low-Emission Agriculture**")
    st.markdown("Choose crops wisely based on carbon emissions, environmental impact, and sustainable farming practices.")

    # Load model
    model = load_model()
    if model is None:
        st.error("❌ Model not found! Please ensure 'best_model.pkl' is in the project folder.")
        return

    # Create two columns - inputs on left, results on right
    col1, col2 = st.columns([1, 1])

    with col1:
        st.subheader("🌍 Farm & Carbon Profile")
        st.write("*Provide details to guide crop selection with low carbon emissions*")

        # Simple input sliders with clear labels
        temperature = st.slider("🌡️ Temperature (°C)", 0, 50, 25,
                               help="Average temperature in your area")

        rainfall = st.slider("💧 Rainfall (mm/year)", 0, 3000, 800,
                            help="Total rainfall your farm receives")

        fertilizer = st.slider("🌱 Fertilizer (kg per hectare)", 0, 300, 80,
                              help="How much fertilizer you use")

        pesticide = st.slider("🐛 Pesticide (kg per hectare)", 0, 30, 5,
                             help="How much pesticide you use")

        irrigation = st.slider("🚿 Irrigation Access (%)", 0, 100, 55,
                              help="What percentage of your land has irrigation")

        soil_quality = st.slider("🌿 Soil Health (0-100)", 0, 100, 60,
                                help="How healthy is your soil? (0=poor, 100=excellent)")

        co2_level = st.slider("🏭 CO2 Emissions (tons)", 0.0, 20.0, 5.0,
                             help="Current carbon emissions from your farming activities (lower is better)")

        # Additional inputs needed for the model
        year = st.slider("📅 Year", 2000, 2030, 2024,
                        help="Current year or year you want to predict for")

        country = st.selectbox("🌍 Country",
                              ["India", "China", "France", "Canada", "USA", "Brazil", "Australia"],
                              help="Select your country")

        region = st.selectbox("📍 Region",
                             ["West Bengal", "North", "Ile-de-France", "Prairies", "California", "Sao Paulo", "New South Wales"],
                             help="Select your region")

        crop_type = st.selectbox("🌾 Crop Type",
                                ["Corn", "Wheat", "Coffee", "Rice", "Soybean", "Cotton"],
                                help="What crop are you growing?")

        extreme_weather = st.slider("⛈️ Extreme Weather Events (per year)", 0, 20, 3,
                                   help="Number of extreme weather events in your area")

        adaptation = st.selectbox("🔧 Adaptation Strategy",
                                 ["Water Management", "Crop Rotation", "No Adaptation", "Organic Farming", "Precision Agriculture"],
                                 help="What adaptation strategies do you use?")

        economic_impact = st.slider("💰 Economic Impact (Million USD)", 0.1, 2.0, 0.8,
                                   help="Economic impact in million USD (estimated)")

        # Predict button
        if st.button("🚀 Predict My Yield!", type="primary", use_container_width=True):
            # Prepare data for model (exactly 16 features in the correct order)
            input_features = np.array([[
                year,  # Year
                temperature,  # Average_Temperature_C
                rainfall,  # Total_Precipitation_mm
                co2_level,  # CO2_Emissions_MT
                extreme_weather,  # Extreme_Weather_Events
                irrigation,  # Irrigation_Access_%
                pesticide,  # Pesticide_Use_KG_per_HA
                fertilizer,  # Fertilizer_Use_KG_per_HA
                soil_quality,  # Soil_Health_Index
                economic_impact,  # Economic_Impact_Million_USD
                temperature * rainfall,  # Temp_x_Precip
                fertilizer * pesticide,  # Fertilizer_x_Pesticide
                irrigation * soil_quality,  # Irrigation_x_Soil
                co2_level / (1 + 0.001),  # CO2_per_Yield
                temperature ** 2,  # Temp_squared
                rainfall ** 2  # Precip_squared
            ]])

            # Make prediction
            with st.spinner("Analyzing your farm data..."):
                predicted_yield = model.predict(input_features)[0]

            # Store results in session state
            st.session_state.predicted_yield = predicted_yield
            st.session_state.show_results = True

    # Results section
    with col2:
        if 'show_results' in st.session_state and st.session_state.show_results:
            st.subheader("📊 Your Results")

            yield_value = st.session_state.predicted_yield

            # Main yield display
            st.metric(label="🌾 Predicted Crop Yield",
                     value=f"{yield_value:.2f} tons per hectare")

            # Carbon efficiency score (based on yield vs CO2 emissions)
            carbon_efficiency = min(100, max(0, (yield_value / (co2_level + 0.1)) * 20))

            # Color-coded carbon efficiency indicator
            if carbon_efficiency >= 70:
                st.success(f"🌿 **Excellent Carbon Efficiency** ({carbon_efficiency:.1f}/100)")
                st.write("This crop selection has LOW carbon emissions relative to yield - RECOMMENDED!")
            elif carbon_efficiency >= 40:
                st.warning(f"⚖️ **Moderate Carbon Efficiency** ({carbon_efficiency:.1f}/100)")
                st.write("Carbon emissions are manageable. Consider optimizing farming practices.")
            else:
                st.error(f"⚠️ **High Carbon Footprint** ({carbon_efficiency:.1f}/100)")
                st.write("This crop selection has HIGH carbon emissions. Consider switching crops or emission-reducing practices.")

            # Economic value estimate
            economic_value = yield_value * 500  # Assuming $500 per ton
            st.metric(label="💰 Estimated Value",
                     value=f"${economic_value:,.0f}")

            # Progress bar for carbon efficiency
            st.subheader("🌍 Carbon Efficiency Level")
            st.progress(carbon_efficiency/100)

            # Additional Real Output Metrics
            st.subheader("📊 Detailed Analysis")

            # Create two columns for detailed metrics
            det_col1, det_col2 = st.columns(2)

            with det_col1:
                st.write("**🌾 Production Metrics:**")
                st.write(f"- Expected Yield: {yield_value:.2f} MT/HA")
                st.write(f"- Total Production Value: ${economic_value:,.0f}")
                st.write(f"- Yield per Unit CO2: {(yield_value/(co2_level+0.1)):.2f} units")

                # Carbon footprint per yield unit
                co2_per_yield_unit = co2_level / max(yield_value, 0.1)
                st.write(f"- CO2 per Yield Unit: {co2_per_yield_unit:.3f} tons")

            with det_col2:
                st.write("**🌍 Environmental Metrics:**")
                st.write(f"- Current CO2 Emissions: {co2_level:.2f} MT")

                # Industry benchmark (assuming 15 MT is industry average)
                industry_avg = 15
                co2_vs_industry = ((co2_level - industry_avg) / industry_avg * 100)
                industry_status = "above" if co2_vs_industry > 0 else "below"
                st.write(f"- vs Industry Average: {abs(co2_vs_industry):.1f}% {industry_status}")

                # Reduction potential
                optimal_co2 = co2_level * 0.7  # 30% reduction potential
                potential_reduction = co2_level - optimal_co2
                st.write(f"- Reduction Potential: {potential_reduction:.2f} MT (30% savings)")

            # Carbon Footprint Breakdown
            st.subheader("🔍 Carbon Footprint Breakdown")
            breakdown_col1, breakdown_col2, breakdown_col3, breakdown_col4 = st.columns(4)

            # Estimate carbon sources (with safety check)
            if co2_level > 0:
                fert_carbon = (fertilizer / 300) * co2_level * 0.4  # ~40% from fertilizer
                pest_carbon = (pesticide / 30) * co2_level * 0.15  # ~15% from pesticide
                energy_carbon = (1 - (irrigation/100)) * co2_level * 0.3  # ~30% energy-related
                other_carbon = co2_level - fert_carbon - pest_carbon - energy_carbon
            else:
                fert_carbon = pest_carbon = energy_carbon = other_carbon = 0

            with breakdown_col1:
                fert_pct = (fert_carbon/(co2_level+0.001)*100) if co2_level > 0 else 0
                st.metric("🌱 Fertilizer", f"{fert_carbon:.2f} MT", f"{fert_pct:.0f}%")

            with breakdown_col2:
                pest_pct = (pest_carbon/(co2_level+0.001)*100) if co2_level > 0 else 0
                st.metric("🐛 Pesticides", f"{pest_carbon:.2f} MT", f"{pest_pct:.0f}%")

            with breakdown_col3:
                energy_pct = (energy_carbon/(co2_level+0.001)*100) if co2_level > 0 else 0
                st.metric("⚡ Energy", f"{energy_carbon:.2f} MT", f"{energy_pct:.0f}%")

            with breakdown_col4:
                other_pct = (other_carbon/(co2_level+0.001)*100) if co2_level > 0 else 0
                st.metric("📦 Other", f"{other_carbon:.2f} MT", f"{other_pct:.0f}%")

            # Environmental Impact Summary
            st.subheader("🌎 Environmental Impact Summary")
            impact_col1, impact_col2 = st.columns(2)

            with impact_col1:
                st.write("**Current Status:**")
                yield_eff = (yield_value/(co2_level+0.001)) if co2_level > 0 else yield_value
                emit_int = (co2_level/max(yield_value, 0.1))
                st.info(f"""
                🌾 Yield Efficiency: {yield_eff:.2f} tons per MT CO2
                🌍 Carbon Efficiency Score: {carbon_efficiency:.1f}/100
                ⚡ Emission Intensity: {emit_int:.3f} MT CO2/ton yield
                """)

            with impact_col2:
                st.write("**Reduction Targets:**")
                target_eff = (yield_value/max(optimal_co2, 0.1)) if optimal_co2 > 0 else 0
                st.warning(f"""
                🎯 Target Reduction: 30% (Save {potential_reduction:.2f} MT)
                📈 Target CO2 Level: {optimal_co2:.2f} MT
                ✅ Target Efficiency: {target_eff:.2f} tons per MT CO2
                """)

            # Sustainability Comparison Table
            st.subheader("📋 Farm Profile Comparison")
            comparison_data = {
                "Parameter": ["Temperature", "Rainfall", "Fertilizer", "Pesticide", "Irrigation", "Soil Health", "CO2 Emissions"],
                "Your Farm": [f"{temperature}°C", f"{rainfall}mm", f"{fertilizer}kg/ha", f"{pesticide}kg/ha",
                             f"{irrigation}%", f"{soil_quality}/100", f"{co2_level}MT"],
                "Optimal Range": ["15-30°C", "600-1500mm", "50-100kg/ha", "2-8kg/ha",
                                 "70-100%", "70-100", "3-8MT"],
                "Status": [
                    "✅" if 15 <= temperature <= 30 else "⚠️",
                    "✅" if 600 <= rainfall <= 1500 else "⚠️",
                    "✅" if 50 <= fertilizer <= 100 else "⚠️",
                    "✅" if 2 <= pesticide <= 8 else "⚠️",
                    "✅" if irrigation >= 70 else "⚠️",
                    "✅" if soil_quality >= 70 else "⚠️",
                    "✅" if (co2_level > 0 and 3 <= co2_level <= 8) else ("✅" if co2_level == 0 else "⚠️")
                ]
            }
            comparison_df = pd.DataFrame(comparison_data)
            st.dataframe(comparison_df, use_container_width=True)

            # Carbon reduction recommendations
            st.subheader("💡 Low-Emission Farming Tips")

            tips = []
            if co2_level > 10 and co2_level > 0:
                tips.append("🌍 HIGH PRIORITY: Reduce CO2 emissions through precision agriculture or renewable energy")
            elif co2_level == 0:
                tips.append("🌟 EXCELLENT: Zero carbon emissions! Maintain this sustainable farming level")
            if fertilizer > 150:
                tips.append("🌱 Reduce fertilizer use - Major source of emissions (especially nitrogen)")
            if pesticide > 10:
                tips.append("🐛 Reduce chemical pesticides - Consider organic or integrated pest management")
            if irrigation < 50:
                tips.append("🚿 Improve irrigation efficiency to reduce energy-related emissions")
            if soil_quality < 50:
                tips.append("🌿 Build soil carbon through composting and regenerative practices")

            if tips:
                for tip in tips:
                    st.write(f"• {tip}")
            else:
                st.success("✅ Excellent! Your farm has optimized carbon footprint and emission practices!")

        else:
            # Placeholder when no results yet
            st.subheader("📊 Results Will Appear Here")
            st.info("Enter your farm details on the left and click 'Predict My Yield!' to see results.")

    # Graph section (always visible)
    st.header("📈 Farm Analysis Charts")

    # Only show graphs if we have data
    if 'show_results' in st.session_state and st.session_state.show_results:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📊 Your Farm Parameters")

            # Create a simple bar chart
            fig, ax = plt.subplots(figsize=(8, 5))

            params = ['Temperature', 'Rainfall', 'Fertilizer', 'Pesticide', 'Irrigation', 'Soil Health']
            values = [temperature/50, rainfall/3000, fertilizer/300, pesticide/30, irrigation/100, soil_quality/100]
            colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']

            bars = ax.bar(params, values, color=colors, alpha=0.7)
            ax.set_ylabel('Normalized Value (0-1)')
            ax.set_title('Farm Parameters Overview')
            ax.set_ylim(0, 1.1)

            # Add value labels
            for bar, val, orig in zip(bars, values, [temperature, rainfall, fertilizer, pesticide, irrigation, soil_quality]):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                       f'{orig:.0f}', ha='center', va='bottom', fontsize=9)

            plt.xticks(rotation=45, ha='right')
            st.pyplot(fig)

        with col2:
            st.subheader("🎯 Yield vs Sustainability")

            # Create a gauge-like chart
            fig, ax = plt.subplots(figsize=(6, 6), subplot_kw={'projection': 'polar'})

            yield_value = st.session_state.predicted_yield
            sustainability = min(100, max(0, yield_value * 10))

            # Create gauge data
            theta = np.linspace(np.pi, 0, 100)
            r = np.ones(100)

            # Color zones
            ax.fill_between(theta[:33], 0, r[:33], color='red', alpha=0.3, label='Low (0-33)')
            ax.fill_between(theta[33:67], 0, r[33:67], color='orange', alpha=0.3, label='Medium (34-66)')
            ax.fill_between(theta[67:], 0, r[67:], color='green', alpha=0.3, label='High (67-100)')

            # Needle showing current sustainability
            needle_angle = np.pi - (sustainability / 100) * np.pi
            ax.plot([needle_angle, needle_angle], [0, 0.8], 'k-', linewidth=4)
            ax.plot(needle_angle, 0.8, 'ko', markersize=8)

            ax.set_title(f'Sustainability Score: {sustainability:.1f}/100\nYield: {yield_value:.2f} tons/ha',
                        fontsize=12, pad=20)
            ax.set_yticklabels([])
            ax.set_xticklabels(['0', '20', '40', '60', '80', '100'])
            ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))

            st.pyplot(fig)
    else:
        st.info("💡 Enter your farm details and click 'Predict My Yield!' to see analysis charts.")
    # Footer
    st.markdown("---")
    st.markdown("**Carbon Footprint Guided Crop Selection System** | Machine Learning for Low-Emission Agriculture | Built with Streamlit & ML")

if __name__ == "__main__":
    main()