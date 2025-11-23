# Systematic Bias Analysis

This section evaluates whether the predictive model exhibits systematic bias across property types, locations, and price segments.  
Using the validation set (n = 1,122), we analyzed residuals and absolute errors grouped by key categorical variables.

---

## 1. Bias by Property Type

Across the validation set, nearly all properties fall under a single category (**SINGLE FAMILY**).  
Because the dataset contains no meaningful variation across property types (only 1 unique value), **no structural bias can be measured** in this dimension.

**Conclusion:**  
The model does not demonstrate observable type-based bias due to insufficient category diversity.

---

## 2. Bias by Location (City and ZIP Code)

The dataset includes **64 mailing cities** and **3 primary SiteZip clusters**.  
Error analysis shows:

### ZIP Code Level Variation
- Some ZIP codes exhibit **consistently higher absolute errors**, with certain areas showing mean AbsError significantly above the dataset median.
- Urban ZIP codes with larger value ranges (e.g., **33547**) tend to produce **larger residual spread**, indicating more complex pricing structures.
- Rural or low-density ZIP codes show **smaller variance** and more consistent predictions.

### Interpretation
This pattern suggests **location-driven value complexity**:
- Densely populated ZIP codes contain more heterogeneous homes → harder to model → higher error.
- Homogeneous ZIP codes allow the model to generalize more accurately.

**Conclusion:**  
The model shows **moderate geographic bias**, particularly underperforming in ZIP codes with high price dispersion.

---

## 3. Bias by Price Range (Low / Medium / High)

From the validation summary:

| Price Range | Mean AbsError | Observation      |
|-------------|----------------|------------------|
| Low         | 9,364          | Lowest error     |
| Medium      | 13,100         | Moderate error   |
| High        | 27,990         | Highest error    |

### Key Finding
Error increases dramatically with price:

- High-value properties show **3× higher error** compared to low-value homes.
- Maximum errors in the High group exceed **$200K+**, suggesting the model struggles with expensive properties.

### Reason
High-value homes often:
- Have complex architectural features not captured in tabular dataset.
- Have greater variance in lot size, extra features, and location desirability.
- Exhibit nonlinear pricing behavior.

**Conclusion:**  
The model **systematically underestimates high-value properties** and performs best in low-to-mid price ranges.

---

## 4. Overall Systematic Bias Conclusion

From all three analyses, the model is generally well-calibrated but exhibits:

### Price-driven bias
- Underprediction of expensive homes  
- Best performance for low-priced homes

### Location-driven bias
- Higher errors in ZIP codes with wide price variance  
- More stable predictions in rural or homogeneous ZIP codes

### No measurable type-based bias
- Dataset contains only one meaningful property type

---

## 5. Recommendations for Improving Bias

### Feature Engineering
- Add squared or log-transformed features (e.g., `log_price`, `log_area`)
- Add interaction features such as `ZIP × HeatedArea`
- Use more granular neighborhood clustering (e.g., KMeans using coordinates)

### Modeling
- Use Gradient Boosting (XGBoost / LightGBM)
- Apply quantile regression to improve tail prediction
- Train specialized submodels for high-value homes

### Data Enrichment
- Incorporate external data such as:
  - School ratings
  - Crime index
  - Distance to highways or points of interest

---

