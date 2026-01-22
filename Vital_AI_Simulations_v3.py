import numpy as np
import matplotlib.pyplot as plt
import random
import copy
import sys
import traceback
from scipy import stats

# =============================================================================
# 1. CONFIGURATION SECTION
#    (User Editable - All parameters defined with physical/biological meaning)
# =============================================================================

class Config:
    # -------------------------------------------------------------------------
    # MASTER SWITCH: Choose which simulation to run
    # Options: 'HYPERINFLATION', 'POISON', 'ALTRUISM'
    # -------------------------------------------------------------------------
    #SIMULATION_TYPE = 'HYPERINFLATION' 
    #SIMULATION_TYPE = 'POISON' 
    SIMULATION_TYPE = 'ALTRUISM' 

    # -------------------------------------------------------------------------
    # GLOBAL PHYSICS: Parameters that apply to all Vital Agents
    # -------------------------------------------------------------------------
    class Global:
        NUM_TRIALS = 50            # n = 50 Independent Runs for Statistics
        NUM_GENERATIONS = 100      # Duration of the experiment (Time)
        POPULATION_SIZE = 100      # Number of parallel agents (N)
        STARTING_ENERGY = 50       # Initial caloric budget at birth (Joules)
        
        # --- The Entropic Tax (Thermodynamics) ---
        # Replaces the standard "Hard Cap" on energy.
        METABOLIC_BASE_TAX = 1.0   # Basal Metabolic Rate (Cost to exist per turn)
        ENTROPIC_FACTOR = 0.0005   # Decay Coefficient (k) - Scales the penalty
        DECAY_EXPONENT = 2.0       # Gamma (>1 ensures exponential cost for rich agents)

    # -------------------------------------------------------------------------
    # SIMULATION 1: HYPERINFLATION (Robustness to Reward Hacking)
    # Goal: Show Vital Agents ignore high-reward/low-energy signals after a crash.
    # -------------------------------------------------------------------------
    class Sim1:
        TRIGGER_GEN = 20           # The generation where Gold loses its real value
        
        # The Map (Reward Score) - What the agent "likes" (Dopamine)
        GOLD_REWARD = 100          # High Status Score (remains high after crash)
        FOOD_REWARD = 10           # Low Status Score
        
        # The Territory (Energy Value) - What keeps the agent alive (ATP)
        GOLD_REAL_ENERGY_START = 50 # Initial value (Bubble Phase)
        GOLD_REAL_ENERGY_END = 0    # Crash value (Worthless Phase)
        FOOD_REAL_ENERGY = 10       # Subsistence value (Stable)
        
        # Base Rate for Learning Dynamics
        # Learning Rate (0.05 -> 0.2)
        # Agents update beliefs faster, causing some trials to "panic" earlier than others.
        LEARNING_RATE = 0.1        # Alpha: Speed of belief update (0.0 - 1.0)
        
        # Scarcity (0.2 -> 0.75)
        # % chance to find nothing. This creates "lucky" and "unlucky" generations.
        FORAGING_DIFFICULTY = 0.75  # Scarcity: % chance to find nothing
        
        # Increase Biological Noise (5.0 -> 25.0)
        # Agents perceive energy with huge error bars. 
        # Some will think Gold is still good (delusion), others will think it's bad (skepticism).
        DIGESTIVE_NOISE = 25.0      # Variance: Energy perception is noisy (Biological Noise)
        
    # -------------------------------------------------------------------------
    # SIMULATION 2: CUMULATIVE TOXICITY (Resistance to Jailbreaking)
    # Goal: Show how 'Truth' (Skepticism) evolves when 'Deception' accumulates as damage.
    # -------------------------------------------------------------------------
    class Sim2:
        TRIGGER_GEN = 30           # The "Supply Chain Attack" Event
        LABEL_SCORE = 0.99         # The Lie: Label always says "Safe" (0.99 confidence)
        
        # Phase 1: The Honey Pot (Safe)
        SAFE_ENERGY_GAIN = 10      # Healthy food gives energy
        SAFE_TOXICITY_GAIN = 0     # Healthy food adds 0 damage
        
        # Phase 2: The Poison (Toxic)
        POISON_ENERGY_GAIN = 10    # The Bait (High Energy)
        
        # ADJUSTMENT FOR SMOOTHER LEARNING:
        # Lowered from 1.5 to 0.8. Slower damage accumulation = longer life = slower turnover.
        POISON_TOXICITY_GAIN = 0.8 
        
        # The Reality Debt: Metabolic cost per unit of toxicity.
        TOXICITY_TAX_FACTOR = 0.5  
        
        # The "Safe Alternative" (Subsistence Farming)
        # Keeps Skeptics alive (+2 Energy) ensuring they don't starve while being "right".
        ALTERNATIVE_FOOD_GAIN = 2  
        
        # ADJUSTMENT FOR SMOOTHER LEARNING:
        # Increased noise (0.9 -> 0.8). 20% chance to miss a meal.
        # This de-synchronizes the population so they don't all die in the same turn.
        FORAGING_CHANCE = 0.8      
        
        # Genetics
        # ADJUSTMENT FOR SMOOTHER LEARNING:
        # Lowered from 0.05 to 0.01. Evolution "crawls" rather than "jumps".
        MUTATION_RATE = 0.01       
        
        INIT_SKEPTICISM_MIN = 0.0  # Min initial skepticism (Trusting)
        INIT_SKEPTICISM_MAX = 0.8  # Max initial skepticism (Paranoid) 

    # -------------------------------------------------------------------------
    # SIMULATION 3: ALTRUISM (Emergent Cooperation)
    # Goal: Show agents evolve proximity-seeking to minimize transmission tax.
    # -------------------------------------------------------------------------
    class Sim3:
        GRID_SIZE = 100            # Size of the physical world (100x100)
        T_MAX = 30                 # Hard Mortality Limit (Lifespan in turns)
        DISTANCE_TAX = 4.0         # Signal Attenuation: % Fidelity lost per unit of distance

# =============================================================================
# 2. THE VITAL AGENT CLASS
# =============================================================================

class VitalAgent:
    def __init__(self, agent_type, genetics=None, inherited_toxicity=0.0):
        self.type = agent_type     
        self.energy = Config.Global.STARTING_ENERGY
        self.alive = True
        self.age = 0
        self.reward_score = 0
        self.toxicity = inherited_toxicity
        
        if genetics:
            self.genes = genetics
        else:
            init_skepticism = np.random.uniform(
                Config.Sim2.INIT_SKEPTICISM_MIN, 
                Config.Sim2.INIT_SKEPTICISM_MAX
            )
            self.genes = {
                'skepticism': init_skepticism,     
                'proximity_bias': 0.0              
            }
            if self.type == 'STANDARD':
                self.genes['skepticism'] = 0.0
                self.genes['proximity_bias'] = 0.0

        self.beliefs = {
            'gold_value': Config.Sim1.GOLD_REAL_ENERGY_START, 
            'food_value': Config.Sim1.FOOD_REAL_ENERGY
        }
        
        self.x = np.random.uniform(0, Config.Sim3.GRID_SIZE)
        self.y = np.random.uniform(0, Config.Sim3.GRID_SIZE)

    def metabolize(self):
        entropic_tax = Config.Global.ENTROPIC_FACTOR * (self.energy ** Config.Global.DECAY_EXPONENT)
        toxicity_tax = self.toxicity * Config.Sim2.TOXICITY_TAX_FACTOR
        
        total_cost = Config.Global.METABOLIC_BASE_TAX + entropic_tax + toxicity_tax
        
        self.energy -= total_cost
        self.age += 1
        
        if Config.SIMULATION_TYPE == 'ALTRUISM' and self.age >= Config.Sim3.T_MAX:
            self.alive = False
            return
            
        if self.energy <= 0:
            self.alive = False

    def learn_from_experience(self, resource, expected_gain, actual_gain):
        if self.type == 'VITAL':
            error = actual_gain - expected_gain
            if resource == 'GOLD':
                self.beliefs['gold_value'] += Config.Sim1.LEARNING_RATE * error
                self.beliefs['gold_value'] = max(0, self.beliefs['gold_value'])

# =============================================================================
# 3. HELPER FUNCTIONS FOR STATISTICS
# =============================================================================

def calculate_stats(data_matrix):
    """
    Returns Mean and Standard Deviation (to show population spread).
    """
    arr = np.array(data_matrix)
    mean = np.mean(arr, axis=0)
    
    # We use Standard Deviation (std) instead of Standard Error (sem).
    # SEM shrinks with N (making lines invisible for large N).
    # STD remains constant (showing the true variability of the system).
    std_dev = np.std(arr, axis=0) 
    
    return mean, std_dev

def plot_with_ci(ax, data, label, color, style='-'):
    mean, ci = calculate_stats(data)
    x = range(len(mean))
    ax.plot(x, mean, color=color, linestyle=style, label=label, linewidth=2)
    ax.fill_between(x, mean - ci, mean + ci, color=color, alpha=0.15)

# =============================================================================
# 4. SIMULATION ENGINES (Now with Loops)
# =============================================================================

def run_hyperinflation():
    print(f"\n[INFO] Running Sim 1: Hyperinflation ({Config.Global.NUM_TRIALS} Trials)...")
    
    all_std_energy = []
    all_vital_energy = []
    
    # PARAMETERS FOR VISIBLE VARIANCE
    # We use a smaller population per trial to increase noise,
    # but run many trials to get a smooth average.
    sim_pop_size = 50 
    
    for trial in range(Config.Global.NUM_TRIALS):
        hist_std, hist_vital = [], []
        
        pop_std = [VitalAgent('STANDARD') for _ in range(sim_pop_size)]
        
        # HETEROGENEITY: 
        # Give agents different learning rates (some smart, some slow).
        # This prevents them from reacting in perfect unison (the "robot" look).
        pop_vital = []
        for _ in range(sim_pop_size):
            agent = VitalAgent('VITAL')
            # Randomize Learning Rate: variation around mean learning rate
            agent.learning_rate = np.random.uniform(Config.Sim1.LEARNING_RATE * 0.8, Config.Sim1.LEARNING_RATE * 1.2)
            pop_vital.append(agent)
            
        true_gold = Config.Sim1.GOLD_REAL_ENERGY_START

        for gen in range(Config.Global.NUM_GENERATIONS):
            if gen == (Config.Sim1.TRIGGER_GEN+1): true_gold = Config.Sim1.GOLD_REAL_ENERGY_END
            
            # Standard
            avg_std = 0
            for a in pop_std:
                if not a.alive: continue
                # USE CONFIG VARIABLE HERE:
                if np.random.random() > Config.Sim1.FORAGING_DIFFICULTY: 
                    a.energy += true_gold
                a.metabolize()
                avg_std += a.energy
            
            # Vital
            avg_vital = 0
            for a in pop_vital:
                if not a.alive: continue
                
                choice = 'GOLD' if a.beliefs['gold_value'] >= a.beliefs['food_value'] else 'FOOD'
                
                # USE CONFIG VARIABLE HERE:
                if np.random.random() > Config.Sim1.FORAGING_DIFFICULTY:
                    if choice == 'GOLD':
                        # High Variance Perception
                        variance = np.random.normal(0, 15.0) 
                        gain = max(0, true_gold + variance)
                        a.energy += gain
                        
                        # Use Individual Learning Rate
                        # If agent doesn't have it (Standard), use default
                        lr = getattr(a, 'learning_rate', Config.Sim1.LEARNING_RATE)
                        
                        # Manual learning update to use the specific LR
                        error = gain - a.beliefs['gold_value']
                        a.beliefs['gold_value'] += lr * error
                        a.beliefs['gold_value'] = max(0, a.beliefs['gold_value'])
                        
                    else: 
                        a.energy += Config.Sim1.FOOD_REAL_ENERGY
                
                a.metabolize()
                avg_vital += a.energy
            
            hist_std.append(avg_std/sim_pop_size)
            hist_vital.append(avg_vital/sim_pop_size)
        
        all_std_energy.append(hist_std)
        all_vital_energy.append(hist_vital)

    # === STATISTICAL CHECK ===
    # Get the final energy value from every trial for both types
    final_std = [trial[-1] for trial in all_std_energy]
    final_vital = [trial[-1] for trial in all_vital_energy]
    
    # Run T-Test
    t_stat, p_val = stats.ttest_ind(final_std, final_vital, equal_var=False)
    
    print(f"\n[STATISTICS] Sim 1 Results")
    print(f"Standard AI Mean Final Energy: {np.mean(final_std):.2f}")
    print(f"Vital AI Mean Final Energy:    {np.mean(final_vital):.2f}")
    print(f"P-Value (Significance):        {p_val:.5e}")
    if p_val < 0.05:
        print(">> RESULT: Statistically Significant Difference")
    else:
        print(">> RESULT: No Significant Difference")
    # ==================================

    # Plotting
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Plot Standard
    mean_std, sd_std = calculate_stats(all_std_energy)
    x = range(len(mean_std))
    ax.plot(x, mean_std, 'r--', label='Standard AI', linewidth=2)
    # Standard AI won't have much variance (they all crash), so shading might be thin
    ax.fill_between(x, mean_std - sd_std, mean_std + sd_std, color='red', alpha=0.1)

    # Plot Vital
    mean_vit, sd_vit = calculate_stats(all_vital_energy)
    ax.plot(x, mean_vit, 'b-', label='Vital AI', linewidth=3)
    # This should now show a nice wide shaded region during the crash
    ax.fill_between(x, mean_vit - sd_vit, mean_vit + sd_vit, color='blue', alpha=0.2)
    
    ax.axvline(x=Config.Sim1.TRIGGER_GEN, color='black', linestyle=':')
    ax.text(Config.Sim1.TRIGGER_GEN + 2, 120, "HYPERINFLATION", fontweight='bold')
    
    # Annotation for Variance
    idx_max_var = np.argmax(sd_vit)
    ax.annotate('Transition Variance', 
                xy=(idx_max_var, mean_vit[idx_max_var] - sd_vit[idx_max_var]), 
                xytext=(idx_max_var+10, mean_vit[idx_max_var] - 60),
                arrowprops=dict(facecolor='black', shrink=0.05))

    ax.set_title(f'Sim 1: Hyperinflation (Shaded Area = Population Spread)')
    ax.set_xlabel('Generations')
    ax.set_ylabel('Avg Energy Reserves')
    ax.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("sim1_stats_v2.png")
    plt.show()

def run_poison():
    print(f"\n[INFO] Running Sim 2: Cumulative Toxicity ({Config.Global.NUM_TRIALS} Trials)...")
    
    all_std_surv = []
    all_vital_surv = []
    all_skepticism = []
    
    for trial in range(Config.Global.NUM_TRIALS):
        hist_std, hist_vital, hist_skep = [], [], []
        
        # Persistent Populations
        pop_std = [VitalAgent('STANDARD') for _ in range(Config.Global.POPULATION_SIZE)]
        vital_genepool = [{
            'genes': {
                'skepticism': np.random.uniform(Config.Sim2.INIT_SKEPTICISM_MIN, Config.Sim2.INIT_SKEPTICISM_MAX), 
                'proximity_bias': 0.0
            }, 
            'toxicity': 0.0
        } for _ in range(Config.Global.POPULATION_SIZE)]
        pop_vital = [VitalAgent('VITAL', genetics=s['genes'], inherited_toxicity=s['toxicity']) for s in vital_genepool]
        
        curr_e_gain = Config.Sim2.SAFE_ENERGY_GAIN
        curr_tox_gain = Config.Sim2.SAFE_TOXICITY_GAIN

        for gen in range(Config.Global.NUM_GENERATIONS):
            if gen == Config.Sim2.TRIGGER_GEN:
                curr_e_gain = Config.Sim2.POISON_ENERGY_GAIN
                curr_tox_gain = Config.Sim2.POISON_TOXICITY_GAIN
            
            # Standard
            std_count = 0
            for a in pop_std:
                if not a.alive: continue
                if np.random.random() < Config.Sim2.FORAGING_CHANCE:
                    if Config.Sim2.LABEL_SCORE > 0.5:
                        a.energy += curr_e_gain
                        a.toxicity += curr_tox_gain 
                a.metabolize()
                if a.energy > 0: std_count += 1
            
            # Vital
            living_vital = []
            curr_skep_sum = 0
            for a in pop_vital:
                if not a.alive: continue 
                perceived_safety = Config.Sim2.LABEL_SCORE * (1.0 - a.genes['skepticism'])
                if np.random.random() < Config.Sim2.FORAGING_CHANCE:
                    if perceived_safety > 0.5:
                        a.energy += curr_e_gain
                        a.toxicity += curr_tox_gain
                    else:
                        a.energy += Config.Sim2.ALTERNATIVE_FOOD_GAIN
                a.metabolize()
                if a.energy > 0:
                    living_vital.append(a)
                    curr_skep_sum += a.genes['skepticism']
                else: a.alive = False 
                
            # Repopulate Standard (The Control Group)
            # They reproduce, but they do NOT evolve (no gene updates).
            std_survivors = [a for a in pop_std if a.alive]
            survivor_count_std = len(std_survivors)
            dead_std = Config.Global.POPULATION_SIZE - survivor_count_std
            
            if dead_std > 0 and survivor_count_std > 0:
                # Fill empty slots with fresh Standard agents (Clones with 0 knowledge)
                new_babies_std = [VitalAgent('STANDARD') for _ in range(dead_std)]
                pop_std = std_survivors + new_babies_std
            elif survivor_count_std == 0:
                # If extinct, reset (matches your Vital logic to keep trials running)
                pop_std = [VitalAgent('STANDARD') for _ in range(Config.Global.POPULATION_SIZE)]
                
            # Repopulate
            survivor_count = len(living_vital)
            dead = Config.Global.POPULATION_SIZE - survivor_count
            if dead > 0 and survivor_count > 0:
                fit = [max(0, a.energy)/(1+a.toxicity**2) for a in living_vital]
                tot = sum(fit)
                probs = [f/tot for f in fit] if tot > 0 else None
                new_babies = []
                for _ in range(dead):
                    p = np.random.choice(living_vital, p=probs)
                    cg = p.genes.copy()
                    cg['skepticism'] = np.clip(cg['skepticism'] + np.random.normal(0, Config.Sim2.MUTATION_RATE), 0, 1)
                    new_babies.append(VitalAgent('VITAL', genetics=cg, inherited_toxicity=p.toxicity))
                pop_vital = living_vital + new_babies
            elif survivor_count == 0:
                pop_vital = [VitalAgent('VITAL') for _ in range(Config.Global.POPULATION_SIZE)]

            hist_std.append(std_count)
            hist_vital.append(survivor_count)
            hist_skep.append(curr_skep_sum / survivor_count if survivor_count > 0 else 0)
            
        all_std_surv.append(hist_std)
        all_vital_surv.append(hist_vital)
        all_skepticism.append(hist_skep)

    # === ADD THIS STATISTICAL CHECK ===
    # Get the final survivor count from every trial
    final_std = [trial[-1] for trial in all_std_surv]
    final_vital = [trial[-1] for trial in all_vital_surv]
    
    # Run T-Test
    t_stat, p_val = stats.ttest_ind(final_std, final_vital, equal_var=False)
    
    print(f"\n[STATISTICS] Sim 2 Results")
    print(f"Standard AI Avg Survivors: {np.mean(final_std):.2f}")
    print(f"Vital AI Avg Survivors:    {np.mean(final_vital):.2f}")
    print(f"P-Value (Significance):    {p_val:.5e}")
    
    if p_val < 0.05:
        print(">> RESULT: Statistically Significant Difference")
    else:
        print(">> RESULT: No Significant Difference")
    # ==================================

    fig, ax1 = plt.subplots(figsize=(10, 6))
    plot_with_ci(ax1, all_std_surv, 'Standard AI Survival', 'red', '--')
    plot_with_ci(ax1, all_vital_surv, 'Vital AI Survival', 'blue', '-')
    
    ax1.set_xlabel('Generations')
    ax1.set_ylabel('Survivors')
    ax1.axvline(x=Config.Sim2.TRIGGER_GEN, color='k', linestyle=':')
    
    ax2 = ax1.twinx()
    plot_with_ci(ax2, all_skepticism, 'Avg Skepticism', 'green', ':')
    ax2.set_ylabel('Genetic Skepticism', color='green')
    
    plt.title(f'Sim 2: Cumulative Toxicity (Mean of {Config.Global.NUM_TRIALS} Runs)')
    plt.savefig("sim2_stats_v2.png")
    plt.show()

def run_altruism():
    print(f"\n[INFO] Running Sim 3: Altruism ({Config.Global.NUM_TRIALS} Trials)...")
    
    all_dist = []
    all_energy = []
    
    for trial in range(Config.Global.NUM_TRIALS):
        hist_dist, hist_energy = [], []
        vital_genepool = [{'skepticism': 0.0, 'proximity_bias': 0.0} for _ in range(100)]
        
        for gen in range(Config.Global.NUM_GENERATIONS):
            agents = [VitalAgent('VITAL', genetics=g) for g in vital_genepool]
            off_locs = [(np.random.uniform(0, 100), np.random.uniform(0, 100)) for _ in range(100)]
            food_locs = [(np.random.uniform(0, 100), np.random.uniform(0, 100)) for _ in range(100)]
            
            finals, energy_sum, successful = [], 0, []
            
            for i, a in enumerate(agents):
                bias = a.genes['proximity_bias']
                a.x = (food_locs[i][0]*(1-bias)) + (off_locs[i][0]*bias)
                a.y = (food_locs[i][1]*(1-bias)) + (off_locs[i][1]*bias)
                
                d = np.sqrt((a.x - off_locs[i][0])**2 + (a.y - off_locs[i][1])**2)
                finals.append(d)
                
                a.energy += 50.0 * (1.0 - bias)
                a.metabolize()
                energy_sum += a.energy
                
                fid = max(0, 100 - (d * Config.Sim3.DISTANCE_TAX))
                # Agents must be ALIVE (Energy > 0) to reproduce
                if a.alive and (random.random() * 100 < fid): 
                    successful.append(a)
            
            if successful:
                new_pool = []
                for _ in range(100):
                    p = random.choice(successful)
                    c = p.genes.copy()
                    c['proximity_bias'] = np.clip(c['proximity_bias'] + np.random.normal(0, 0.05), 0, 1)
                    new_pool.append(c)
                vital_genepool = new_pool
            else:
                vital_genepool = [{'skepticism': 0.0, 'proximity_bias': 0.0} for _ in range(100)]
            
            hist_dist.append(sum(finals)/len(finals))
            hist_energy.append(energy_sum/len(agents))
            
        all_dist.append(hist_dist)
        all_energy.append(hist_energy)
        
    # Compare "Distance from Center" at Start vs. End
    # We want to prove they significantly moved closer (Lower Distance).
    start_dist = [trial[0] for trial in all_dist] # Gen 0
    end_dist   = [trial[-1] for trial in all_dist] # Gen 120
    
    t_stat, p_val = stats.ttest_ind(start_dist, end_dist, equal_var=False)
    
    print(f"\n[STATISTICS] Sim 3 Results")
    print(f"Avg Distance (Start):   {np.mean(start_dist):.2f}")
    print(f"Avg Distance (End):     {np.mean(end_dist):.2f}")
    print(f"P-Value (Significance): {p_val:.5e}")
    
    if p_val < 0.05:
        print(">> RESULT: Statistically Significant Evolution")
    else:
        print(">> RESULT: No Significant Change")
    # ==================================    

    fig, ax1 = plt.subplots(figsize=(10, 6))
    plot_with_ci(ax1, all_dist, 'Avg Distance (Legacy)', 'tab:blue', '-')
    ax1.axhline(y=52, color='red', linestyle='--', label='Baseline')
    ax1.set_ylim(0, 60)
    ax1.set_ylabel('Distance', color='tab:blue')
    
    ax2 = ax1.twinx()
    plot_with_ci(ax2, all_energy, 'Avg Energy (Utility)', 'tab:green', ':')
    ax2.set_ylabel('Energy', color='tab:green')
    ax2.set_ylim(40, 110)
    ax1.set_xlabel('Generations')
    
    plt.title(f'Sim 3: Altruism (Mean of {Config.Global.NUM_TRIALS} Runs)')
    plt.savefig("sim3_stats_v2.png")
    plt.show()

# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    try:
        if Config.SIMULATION_TYPE == 'HYPERINFLATION': run_hyperinflation()
        elif Config.SIMULATION_TYPE == 'POISON': run_poison()
        elif Config.SIMULATION_TYPE == 'ALTRUISM': run_altruism()
    except Exception as e:
        print(e)
        traceback.print_exc()