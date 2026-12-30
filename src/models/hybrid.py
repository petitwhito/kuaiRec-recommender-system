import lightgbm as lgb
import pickle

class LightGBMModel:
    """Hybrid model using LightGBM."""
    
    def __init__(self, params=None):
        """Set up LightGBM model with default or custom parameters."""
        # Default parameters
        if params is None:
            self.params = {
                'objective': 'regression',
                'metric': 'rmse',
                'boosting_type': 'gbdt',
                'num_leaves': 31,
                'learning_rate': 0.05,
                'feature_fraction': 0.9,
                'bagging_fraction': 0.8,
                'bagging_freq': 5,
                'device_type': 'gpu',
                'verbose': 100
            }
        else:
            self.params = params
        
        self.model = None
        self.feature_names = None
        # Category -> code mapping learned in fit(), reused in predict().
        # Re-deriving codes from the prediction frame alone shifts them
        # whenever a category is absent there (e.g. only 'b' present
        # would be coded 0 instead of its training code 1), and an
        # unseen category would collide with a known one's code.
        self.category_maps = {}
    
    def fit(self, train_features_df, feature_columns=None,
           num_boost_round=1000):
        """Train model on the given features."""
        # Figure out which columns to use as features
        if feature_columns is None:
            exclude_cols = ['user_id', 'video_id', 'watch_ratio', 'time', 'date', 'timestamp', 'datetime']
            feature_columns = [col for col in train_features_df.columns if col not in exclude_cols]
        
        if len(train_features_df) < 2:
            raise ValueError(
                "need at least 2 rows to train and validate, "
                f"got {len(train_features_df)}"
            )

        self.feature_names = list(feature_columns)

        # Get features and target (copy: encoding must not write into
        # a slice of the caller's frame)
        X = train_features_df[feature_columns].copy()
        y = train_features_df['watch_ratio']

        # Handle categorical variables, remembering the codes so
        # predict() applies exactly the same encoding. Categories keep
        # the order pandas assigns in fit() (sorted for strings), so
        # codes for a full-category frame are unchanged.
        self.category_maps = {}
        for col in X.select_dtypes(include=['object', 'category']).columns:
            categories = X[col].astype('category').cat.categories
            self.category_maps[col] = {cat: code for code, cat in enumerate(categories)}
            X[col] = X[col].map(self.category_maps[col]).fillna(-1).astype(int)

        # Create train/validation split. int(0.2 * n) is 0 for n < 5,
        # and iloc[:-0] / iloc[-0:] then made the train set empty and
        # the validation set the whole frame; keep at least one row
        # on each side instead.
        valid_size = min(len(X) - 1, max(1, int(0.2 * len(X))))
        X_train, X_valid = X.iloc[:-valid_size], X.iloc[-valid_size:]
        y_train, y_valid = y.iloc[:-valid_size], y.iloc[-valid_size:]
        
        # Set up LightGBM datasets
        # The encoded columns are ints by now, so select_dtypes would
        # find no 'category' columns and LightGBM would treat them as
        # ordered numbers; name them explicitly.
        categorical_features = list(self.category_maps)
        train_data = lgb.Dataset(X_train, label=y_train, categorical_feature=categorical_features)
        valid_data = lgb.Dataset(X_valid, label=y_valid, reference=train_data, categorical_feature=categorical_features)
        
        # Train the model
        self.model = lgb.train(
            self.params,
            train_data,
            num_boost_round=num_boost_round,
            valid_sets=[valid_data]
        )
        
        return self
    
    def predict(self, features):
        """Make predictions for the given features."""
        if self.model is None or self.feature_names is None:
            raise RuntimeError("model is not fitted yet: call fit() or load() first")

        # Prepare feature data
        X = features[self.feature_names].copy()

        # Handle categorical variables with the codes learned in
        # fit(); unseen or missing categories get -1 instead of
        # colliding with a known category's code.
        for col, mapping in self.category_maps.items():
            X[col] = X[col].map(mapping).fillna(-1).astype(int)
        
        # Generate predictions
        return self.model.predict(X)
    
    def save(self, filepath):
        """Save model to disk."""
        if self.model is None:
            raise RuntimeError("model is not fitted yet: call fit() or load() first")

        # Save the model itself
        self.model.save_model(filepath + '.model')

        # Save feature names and the category encoding separately,
        # so a loaded model encodes categories like the fitted one.
        with open(filepath + '.features', 'wb') as f:
            pickle.dump({
                'feature_names': self.feature_names,
                'category_maps': self.category_maps,
            }, f)
    
    @classmethod
    def load(cls, filepath):
        """Load model from disk."""
        model = cls()
        
        # Load the model
        model.model = lgb.Booster(model_file=filepath + '.model')
        
        # Load feature names and category encoding. Older saves
        # stored only the feature-name list; those still load, but
        # without a category mapping (predict() then passes the raw
        # columns through, as before this fix).
        with open(filepath + '.features', 'rb') as f:
            saved = pickle.load(f)
        if isinstance(saved, dict):
            model.feature_names = saved['feature_names']
            model.category_maps = saved.get('category_maps', {})
        else:
            model.feature_names = saved
            model.category_maps = {}
        
        return model 