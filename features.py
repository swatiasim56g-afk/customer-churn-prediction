import numpy as np

def add_features(X):
    X = X.copy()
    services = ["PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
                "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
    X["NumServices"] = X[services].eq("Yes").sum(axis=1)
    X["AvgMonthlySpend"] = X["TotalCharges"] / X["tenure"].clip(lower=1)
    X["AutoPay"] = X["PaymentMethod"].str.contains("automatic").astype(int)
    X["TenureGroup"] = np.select([X["tenure"] <= 12, X["tenure"] <= 24, X["tenure"] <= 48],
                                 ["0-12", "13-24", "25-48"], default="49+")
    return X
