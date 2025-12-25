from pgmpy.models import BayesianNetwork
from pgmpy.factors.discrete import TabularCPD
from pgmpy.inference import VariableElimination

# Define network structure
model = BayesianNetwork([
    ('Smoking', 'Infection'),
    ('AgeGroup', 'Infection'),
    ('Pollution', 'Infection'),
    ('Infection', 'Fever'),
    ('Infection', 'Cough'),
    ('Infection', 'Breathlessness')
])

# CPDs for root nodes
cpd_smoking = TabularCPD(
    variable='Smoking',
    variable_card=2,
    values=[[0.7], [0.3]]
)

cpd_age = TabularCPD(
    variable='AgeGroup',
    variable_card=2,
    values=[[0.6], [0.4]]
)

cpd_pollution = TabularCPD(
    variable='Pollution',
    variable_card=2,
    values=[[0.5], [0.5]]
)

# CPD for Infection
cpd_infection = TabularCPD(
    variable='Infection',
    variable_card=2,
    values=[
        [0.95, 0.90, 0.85, 0.75, 0.80, 0.65, 0.55, 0.35],
        [0.05, 0.10, 0.15, 0.25, 0.20, 0.35, 0.45, 0.65]
    ],
    evidence=['Smoking', 'AgeGroup', 'Pollution'],
    evidence_card=[2, 2, 2]
)

# CPDs for symptoms
cpd_fever = TabularCPD(
    variable='Fever',
    variable_card=2,
    values=[[0.90, 0.15],
            [0.10, 0.85]],
    evidence=['Infection'],
    evidence_card=[2]
)

cpd_cough = TabularCPD(
    variable='Cough',
    variable_card=2,
    values=[[0.80, 0.10],
            [0.20, 0.90]],
    evidence=['Infection'],
    evidence_card=[2]
)

cpd_breath = TabularCPD(
    variable='Breathlessness',
    variable_card=2,
    values=[[0.95, 0.30],
            [0.05, 0.70]],
    evidence=['Infection'],
    evidence_card=[2]
)

# Add CPDs to model
model.add_cpds(
    cpd_smoking,
    cpd_age,
    cpd_pollution,
    cpd_infection,
    cpd_fever,
    cpd_cough,
    cpd_breath
)

# Validate model
assert model.check_model()

# Inference
infer = VariableElimination(model)

query = infer.query(
    variables=['Infection'],
    evidence={
        'Smoking': 0,      # No
        'AgeGroup': 1,     # Old
        'Pollution': 1,    # High
        'Fever': 1,
        'Cough': 1
    }
)

print(query)
