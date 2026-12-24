# Hyperparameter tuning

<span class="badge">65 minutes</span>
<span class="badge">Needs: Regularization</span>

You have now met a long list of numbers that you choose rather than learn: the
learning rate, the number of layers, the width of each one, the dropout rate,
the batch size. Guessing them one at a time by hand is slow and it is not
reproducible. This page is how to search them properly.

!!! note "This page is being written"

    Planned sections:

    - Parameters the model learns, against hyperparameters you choose
    - Why hand tuning stops working once there is more than one knob
    - Building a model that accepts its own hyperparameters as arguments
    - Grid search, random search, Hyperband and Bayesian optimisation
    - Why random search beats grid search more often than people expect
    - Running a search with Keras Tuner
    - Reading the results, and choosing with the validation set rather than the test set
    - Knowing when to stop searching
