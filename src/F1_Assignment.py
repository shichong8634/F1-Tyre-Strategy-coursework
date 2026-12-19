# F1-2026-assignment.py
#
# Numerical optimisation assignment that will simulate an F1 car and its tyre usage to help determine
# the fastest strategy to win a race. We will model tyre degradation and its affect on lap time, along
# with the reducing fuel load in a car to model how the tyres wear over time.

# imports needed to make this script work
import copy
import random
import unittest
from enum import Enum

import numpy as np
import pyswarms as ps
from deap import base, creator, tools
from matplotlib import pyplot as plt
from simanneal import Annealer

# constants for the simulation
STARTING_FUEL = 100.0 # starting fuel of all cars (Kg)
FUEL_PER_LAP = 1.5 # fuel used per lap (Kg)
BASE_LAP_TIME = 90.0 # base laptime for all cars to begin
PITSTOP_TIME = 24.0 # the amount of time it takes to complete a pit stop. includes pit entry, stop, and exit
RACE_LAPS = 52 # the total number of laps in the race. We will use silverstone as the example here

# Global setting for GA(Genetic Algorithms)
ga_initial_type = None
ga_num_stop = 0
ga_car = None

# constants that define the likely hood of two individuals having crossover
# performed and the probability that a child will be mutated. needed for the
# DEAP library
CXPB = 0.6
MUTPB = 0.15

# enumerator for the tyre compounds
class Compound(Enum):
    SOFT = 0
    MEDIUM = 1
    HARD = 2

# constants that represent the characteristics of each tyre
INITIAL_GRIP = [2.0, 1.7, 1.4]
INITIAL_DEG = [0.04, 0.03, 0.02]
SWITCH_POINT = [1.8, 1.3, 0.85]
SWITCH_DEG = [1.2, 1.2, 1.2]

class UnitTests (unittest.TestCase):
    # will check that the tyre equality function is working
    def testTyreEquality(self):
        soft_tyre_1 = Tyre(Compound.SOFT)
        soft_tyre_2 = Tyre(Compound.SOFT)
        hard_tyre = Tyre(Compound.HARD)

        # test that the comparison is working as intended
        self.assertTrue(soft_tyre_1 == soft_tyre_2)
        self.assertFalse(soft_tyre_1 == hard_tyre)

    # will check that the tyre reset function is working
    def testTyreReset(self):
        # mess with the grip and deg of a tyre. reset it and check it works
        tyre = Tyre(Compound.MEDIUM)
        tyre.grip = 1.0
        tyre.deg = 3.0
        tyre.reset()
        self.assertTrue(tyre.grip == INITIAL_GRIP[tyre.compound.value])
        self.assertTrue(tyre.deg == INITIAL_DEG[tyre.compound.value])

    # will check that the tyre grip degradation is working correctly for the soft tyre
    def testSoftTyreDegradation(self):
        # run a simulation of the soft tyre over the whole race distance and sample four values over the range to see that the tyre is degrading correctly
        tyre = Tyre(Compound.SOFT)
        values = testTyreGripDegradation(tyre, STARTING_FUEL, RACE_LAPS)
        self.assertAlmostEqual(1.9600, values[0], delta=0.0001)
        self.assertAlmostEqual(0.0000, values[18], delta=0.0001)
        self.assertAlmostEqual(1.7136, values[6], delta=0.0001)
        self.assertAlmostEqual(1.1829, values[12], delta=0.0001)

    # will check that the tyre grip degradation is working correctly for the medium tyre
    def testMediumTyreDegradation(self):
        # run a simulation of the medium tyre over the whole race distance and sample four values over the range to see that the tyre is degrading correctly
        tyre = Tyre(Compound.MEDIUM)
        values = testTyreGripDegradation(tyre, STARTING_FUEL, RACE_LAPS)
        self.assertAlmostEqual(1.6700, values[0], delta=0.0001)
        self.assertAlmostEqual(0.0000, values[27], delta=0.0001)
        self.assertAlmostEqual(1.4025, values[9], delta=0.0001)
        self.assertAlmostEqual(1.0410, values[18], delta=0.0001)

    # will check that the tyre grip degradation is working correctly for the hard tyre
    def testHardTyreDegradation(self):
        # run a simulation of the hard tyre over the whole race distance and sample four values over the range to see that the tyre is degrading correctly
        tyre = Tyre(Compound.HARD)
        values = testTyreGripDegradation(tyre, STARTING_FUEL, RACE_LAPS)
        self.assertAlmostEqual(1.3800, values[0], delta=0.0001)
        self.assertAlmostEqual(0.0000, values[42], delta=0.0001)
        self.assertAlmostEqual(1.1038, values[14], delta=0.0001)
        self.assertAlmostEqual(0.8346, values[28], delta=0.0001)

    # will check that the laptime degradation is working correctly for the soft tyre
    def testSoftLapTimeProgression(self):
        # run a simulation of the soft tyre over the whole race distance and sample four times over the range to check for correctness
        tyre = Tyre(Compound.SOFT)
        values = testTyreLapDegradation(tyre, STARTING_FUEL, RACE_LAPS)
        self.assertAlmostEqual(88.040, values[0], delta=0.001)
        self.assertAlmostEqual(91.460, values[18], delta=0.001)
        self.assertAlmostEqual(88.106, values[6], delta=0.001)
        self.assertAlmostEqual(88.457, values[12], delta=0.001)

    # will check that the laptime degradation is working correctly for the medium tyre
    def testMediumLapTimeProgression(self):
        # run a simulation of the medium tyre over the whole race distance and sample four times over the range to check for correctness
        tyre = Tyre(Compound.MEDIUM)
        values = testTyreLapDegradation(tyre, STARTING_FUEL, RACE_LAPS)
        self.assertAlmostEqual(88.330, values[0], delta=0.001)
        self.assertAlmostEqual(91.190, values[27], delta=0.001)
        self.assertAlmostEqual(88.328, values[9], delta=0.001)
        self.assertAlmostEqual(88.419, values[18], delta=0.001)

    # will check that the laptime degradation is working correctly for the hard tyre
    def testHardLapTimeProgression(self):
        # run a simulation of the hard tyre over the whole race distance and sample four times over the range to check for correctness
        tyre = Tyre(Compound.HARD)
        values = testTyreLapDegradation(tyre, STARTING_FUEL, RACE_LAPS)
        self.assertAlmostEqual(88.620, values[0], delta=0.001)
        self.assertAlmostEqual(90.740, values[42], delta=0.001)
        self.assertAlmostEqual(88.476, values[14], delta=0.001)
        self.assertAlmostEqual(88.325, values[28], delta=0.001)

    # will check to see if the strategy validation is working
    def testIsValidStrategy(self):
        # create a car with just an initial tyre and no stops. This should fail
        car = Car(1.0, 1.0, Compound.MEDIUM, [], [], RACE_LAPS)
        self.assertFalse(car.isValidStrategy())

        # have more compounds than laps and vice versa. both should fail
        car = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT, Compound.HARD], [22], RACE_LAPS)
        self.assertFalse(car.isValidStrategy())
        car = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT], [22, 44], RACE_LAPS)
        self.assertFalse(car.isValidStrategy())

        # have a strategy with one compound only. it should fail
        car = Car(1.0, 1.0, Compound.SOFT, [Compound.SOFT], [22], RACE_LAPS)
        self.assertFalse(car.isValidStrategy())

        # strategies that have a 0 lap and more than the number of laps. both should fail
        car = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT], [0], RACE_LAPS)
        self.assertFalse(car.isValidStrategy())
        car = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT], [RACE_LAPS], RACE_LAPS)
        self.assertFalse(car.isValidStrategy())

        # strategies must have the pit laps in increasing order. the first should fail the second should pass
        car = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT, Compound.SOFT], [44, 22], RACE_LAPS)
        self.assertFalse(car.isValidStrategy())
        car = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT, Compound.SOFT], [22, 44], RACE_LAPS)
        self.assertTrue(car.isValidStrategy())

    # test to see if the reset functionality of the Car works correctly
    def testResetCar(self):
        # create a car, reduce the fuel and alter the grip level of all three tyres
        car = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT, Compound.HARD], [22, 44], RACE_LAPS)
        car.fuel = 30.0
        car.initial_tyre.grip = 0.3
        car.pitstop_tyres[0].grip = 0.5
        car.pitstop_tyres[1].grip = 0.5

        # reset the car. the starting fuel should be back to the initial, and all three tyres should appear like new
        car.reset()
        self.assertTrue(car.fuel == STARTING_FUEL)
        self.assertTrue(car.initial_tyre == Compound.MEDIUM)
        self.assertTrue(car.pitstop_tyres[0] == Compound.SOFT)
        self.assertTrue(car.pitstop_tyres[1] == Compound.HARD)

    # test to see if the race simulation works correctly
    def testRaceSimulation(self):
        # create a car, reduce the fuel and alter the grip level of all three tyres
        car = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT, Compound.HARD], [22, 44], RACE_LAPS)
        car.simulateRace()

        print("Total time:", car.total_race_time)
        print("Lap 1:", car.laptimes[0])
        print("Lap 10:", car.laptimes[9])
        print("Lap 20:", car.laptimes[19])
        print("Lap 30:", car.laptimes[29])
        print("Lap 40:", car.laptimes[39])
        print("Lap 52:", car.laptimes[51])

        # check that the overall race time and a sample of laps are ok
        self.assertAlmostEqual(4625.8274, car.total_race_time, delta=0.001)
        self.assertAlmostEqual(88.3000, car.laptimes[0], delta=0.001)
        self.assertAlmostEqual(88.2980, car.laptimes[9], delta=0.001)
        self.assertAlmostEqual(88.3889, car.laptimes[19], delta=0.001)
        self.assertAlmostEqual(87.3589, car.laptimes[29], delta=0.001)
        self.assertAlmostEqual(87.8923, car.laptimes[39], delta=0.001)
        self.assertAlmostEqual(87.1797, car.laptimes[51], delta=0.001)

class Tyre:

    # Implement the initialization function
    def __init__(self, compound):
        self.compound = compound  ## save current tire type
        index = compound.value

        self.grip = INITIAL_GRIP[index]  ## Set the 'grip' parameter based on the tire type.
        self.deg = INITIAL_DEG[index]  ## Set the 'deg' parameter based on the tire type.
        self.switch_point = SWITCH_POINT[index]  ## Set the 'switch_point' parameter based on the tire type.
        self.switch_deg = SWITCH_DEG[index]  ## Set the 'deg' parameter based on the tire type.

    # checks if two tyres are the same
    def __eq__(self, other):
        if isinstance(other, Tyre):
            if self.compound == other.compound:
                return True
            else:
                return False

        elif isinstance(other, Compound):
            if self.compound == other:
                return True
            else:
                return False

        else:
            return False

    # assumes a lap has been completed on the tyre will reduce the grip and update the deg
    # accordingly. grip and wear will also be adjusted relative to the fuel effect
    def addLap(self, fuel, grip_loss_factor):

        effect = fuel_effect(fuel)  ## Calculate fuel impact. For example, with 100kg of fuel, teh effect is approximately equal to 1.0

        if self.grip > self.switch_point:  ## Determine whether it is in the linear wear stage
            grip_loss = self.deg * effect * grip_loss_factor
            self.grip = self.grip - grip_loss
        elif self.grip > 0.2:  ## Determine whether the high-wear stage has been reached
            self.deg = self.switch_deg * self.deg * effect
            grip_loss = self.deg  * grip_loss_factor
            self.grip = self.grip - grip_loss

        else: self.grip = 0  ##When a tire fails completely


    # calculates the lap time of the current tyre given the current fuel load
    def calculateLapTime(self, fuel, lap_time_factor):
        time = BASE_LAP_TIME * lap_time_factor  ## record the time originally required for the race
        if self.grip >= 0.2:  ## determining whether tire grip is sufficient
            time = time - self.grip
        else: time = time + 2  ## If tire grip is insufficient, add 2 seconds.

        fuel_time = 2 * (1 - fuel / STARTING_FUEL)  ## calculate how much time a race car saves by reducing its fuel load.

        time = time - fuel_time
        return time

    # resets the tyre to its initial state
    def reset(self):
        index = self.compound.value

        self.grip = INITIAL_GRIP[index]
        self.deg = INITIAL_DEG[index]
        self.switch_point = SWITCH_POINT[index]
        self.switch_deg = SWITCH_DEG[index]

# class that defines a car. This will also contain details of a strategy for this car as well
class Car:
    # constructor for the class, will take in a modifiers to determine how fast the car is,
    # how easy it is on its tyres, and details of a strategy (start tyre, tyres for pitstops, and pitstop laps)
    def __init__(self, lap_time_factor, grip_loss_factor, initial_tyre, pitstop_tyres, pitstop_laps, laps):

        self.fuel = STARTING_FUEL
        self.lap_time_factor = lap_time_factor
        self.grip_loss_factor = grip_loss_factor
        self.initial_tyre = Tyre(initial_tyre)

        ### store the tire objects to be fitted after each pit stop
        self.pitstop_tyres = []

        ### Create the tyres for pit stops
        ### Convert the tire type required for each pit stop into an actual `Tyre` object, and store these in a list.
        for i in range(len(pitstop_tyres)):
            tyre = Tyre(pitstop_tyres[i])
            self.pitstop_tyres.append(tyre)

        self.pitstop_laps = pitstop_laps
        self.laps = laps

        self.total_race_time = 0
        self.laptimes = []

    # picks a tyre compound at random and changes it
    def changeCompound(self):
        number_of_stops = len(self.pitstop_tyres)  ## Check if there is at least one pit stop

        if number_of_stops > 0:
            stop = random.randint(0, number_of_stops - 1)  ##Choose a random pit stop

            ### Choose a random tyre compound
            new_compound = random.choice([
                Compound.SOFT,
                Compound.MEDIUM,
                Compound.HARD
            ])

            # Change the tyre compound
            self.pitstop_tyres[stop].compound = new_compound

            # Reset the tyre
            self.pitstop_tyres[stop].reset()



    # picks a pit lap at random and increments or decrements it
    def changeLap(self):
        number_of_stops = len(self.pitstop_laps)  ## Check if there is at least one pit stop

        if number_of_stops > 0:
            stop = random.randint(0, number_of_stops - 1)  ## Choose a random pit stop

            ### Randomly generate either 0 or 1, with each outcome having a 50% probability. If the result is 0, set `change` to -1 (decrement by one lap); if the result is 1, set it to 1 (increment by one lap).
            change = random.randint(0, 1)
            if change == 0:
                change = -1
            else:
                change = 1

            self.pitstop_laps[stop] = self.pitstop_laps[stop] + change  ##change the pit stop lap

    # energy as required by simulated annealing. this will run the race simulation and
    # return the overall race time
    def energy(self):
        self.simulateRace()  ## Run the race simulation
        return self.total_race_time  ## Return the total race time

    # method that will determine if the current strategy is a valid strategy. The idea being is that
    # bad strategies that break the rules should be deliberatly badly marked so they are unfavouself.assertAlmostEqual(4625.8274, car.laptimes[0], delta=0.001)red
    # solutions
    def isValidStrategy(self):
        number_of_stops = len(self.pitstop_laps)  ## Calculate the number of pit stop.

        ### Check whether there is at least one pit stop or not.
        if number_of_stops == 0:
            return False

        number_of_tyres = len(self.pitstop_tyres)  ## Check the number of tires

        if number_of_tyres != number_of_stops:   ## Check the number of tires
            return False

        same_tyre = True

        ### Check if different tyres are used
        for i in range(number_of_tyres):
            current_tyre = self.pitstop_tyres[i]

            if current_tyre.compound != self.initial_tyre.compound:
                same_tyre = False

        if same_tyre == True:
            return False

        ### Check each pit stop lap
        for i in range(number_of_stops):
            current_lap = self.pitstop_laps[i]

            if current_lap == 0:
                return False
            if current_lap < 0:
                return False
            ### The pit stop lap uses an index starting from 0. The last lap index is self.laps - 1, so a pit stop cannot happen on the last lap.
            if current_lap >= self.laps -1:
                return False

        ### Check the order of pit stops
        for i in range(1, number_of_stops):
            previous_lap = self.pitstop_laps[i -1]
            current_lap = self.pitstop_laps[i]
            if current_lap <= previous_lap:
                return False

        return True



    # defines a move as this has to be conservative we will either increment or decrement a
    # pit in lap or change a compound in a pit stop
    def move(self):
        change = random.randint(0, 1)
        if change == 0:
            self.changeCompound()
        else:
            self.changeLap()

    # method that will reset the car and strategy to its starting values for another simulation
    def reset(self):
        self.fuel = STARTING_FUEL  ## Reset the fuel to the starting amount
        self.initial_tyre.reset()  ## Reset the starting tyre

        for i in range(len(self.pitstop_tyres)):  ## Reset all tyres used for pit stops
            self.pitstop_tyres[i].reset()

        self.total_race_time = 0  ## Reset the total race time
        self.laptimes = []  ##clear all recorded lap times

    # method that will simulate a race with the current car and strategy

    def simulateRace(self):


        self.reset()  ## Reset the car


        if self.isValidStrategy() == False:  ## Check the strategy
            self.total_race_time = 10000
            return


        self.total_race_time = 5  ## Starting time


        current_tyre = self.initial_tyre

        ### Run the race
        for lap in range(1, self.laps + 1):

            lap_time = current_tyre.calculateLapTime(self.fuel, self.lap_time_factor)  ## Calculate lap time

            current_tyre.addLap(self.fuel, self.grip_loss_factor)  ## Add tyre wear

            self.fuel = self.fuel - FUEL_PER_LAP  ## Reduce fuel


            for i in range(len(self.pitstop_laps)):  ## Check pit stop

                if lap == self.pitstop_laps[i] + 1:

                    lap_time = lap_time + PITSTOP_TIME

                    current_tyre = self.pitstop_tyres[i]


            self.laptimes.append(lap_time)  ## Save lap time

            self.total_race_time = self.total_race_time + lap_time  ## Add to total time


# wrapper class around a strategy for annealing purposes
class StrategyAnnealer(Annealer):
    ### initialise the clssa
    def __init__(self, state):
        Annealer.__init__(self, state)

    ### change the strategy
    def move(self):
        self.state.move()

    ### get the race time
    def energy(self):
        return self.state.energy()

# container for the strategy class for doing Genetic Algorihtms
class StrategyGA:
    # constructor that will take in a car and will initialise a strategy for it
    def __init__(self):
        global ga_num_stop, ga_initial_type
        self.initial_tyre = ga_initial_type
        self.pitstop_tyres = []
        self.pitstop_laps = []
        ### list of available tyres
        tyres = [Compound.SOFT, Compound.MEDIUM, Compound.HARD]

        # generate pit stop tyres
        for i in range(ga_num_stop):
            tyre = random.choice(tyres)

            # make sure the strategy uses different compounds
            if i == 0:
                while tyre == ga_initial_type:
                    tyre = random.choice(tyres)
            self.pitstop_tyres.append(tyre)

        # generate pit stop laps
        for i in range(ga_num_stop):
            lap = random.randint(1, RACE_LAPS - 2)
            while lap in self.pitstop_laps:
                lap = random.randint(1, RACE_LAPS - 2)
            self.pitstop_laps.append(lap)


        self.pitstop_laps.sort()  ## Sort the pit stop laps


        


# function that will perform one point crossover to generate children
def crossoverStrategy(ind1, ind2):
    child1 = []
    child2 = []
    ### Select genes from the two parents
    for i in range(len(ind1)):
        gene1 = rouletteWheel(ind1[i], ind2[i])
        gene2 = rouletteWheel(ind1[i], ind2[i])

        child1.append(gene1)
        child2.append(gene2)

    ### Sort the pit stops by lap number
    for i in range(0, len(child1), 2):
        for j in range(i +2, len(child1), 2):
            if child1[i + 1] > child1[j + 1]:
                temp = child1[i]
                child1[i] = child1[j]
                child1[j] = temp

                temp = child1[i + 1]
                child1[i +1] = child1[j + 1]
                child1[j + 1] = temp

    for i in range(0, len(child2), 2):
        for j in range(i + 2, len(child2), 2):
            if child2[i + 1] > child2[j + 1]:
                temp = child2[i]
                child2[i] = child2[j]
                child2[j] = temp

                temp = child2[i + 1]
                child2[i + 1] = child2[j + 1]
                child2[j +1] = temp

    # update
    ind1[:] = child1
    ind2[:] = child2

    return ind1, ind2

# function that will evaluate a strategy
def evaluateStrategy(individual):
    global ga_car

    pitstop_tyres = []
    pitstop_laps = []

    ### Get tyre and lap information from the individual
    for i in range(0, len(individual), 2):
        pitstop_tyres.append(individual[i])
        pitstop_laps.append(individual[i + 1])

    ### Create a new car with this strategy
    car = Car(
        ga_car.lap_time_factor,
        ga_car.grip_loss_factor,
        ga_car.initial_tyre.compound,
        pitstop_tyres,
        pitstop_laps,
        ga_car.laps
    )

    car.simulateRace()

    return (car.total_race_time,)

# models the effect fuel will have depending on how much fuel is left in the tank. what this should do is produce a value in the range [0.88, 1.0] as removing fuel should not entirely remove tyre wear
def fuel_effect(current_fuel):
        effect = 0.88 + current_fuel / (8.3333 * STARTING_FUEL)
        return effect  # Return the calculation result to the code that calls it.

# function that will generate the initial strategy for particle swarm optimisation
# the car is needed to set the initial tyre and the number of stops needed
def generateInitialStrategies(num_particles, car):
    pass

# function that will run genetic algorithms to try and find the best strategy for the given scenario
# NOTE: you will need to use the global keyword in your code here
def geneticAlgorithmsStrategy(car):
    global ga_initial_type, ga_num_stop, ga_car

    ga_initial_type = car.initial_tyre.compound
    ga_num_stop = len(car.pitstop_laps)
    ga_car = car

    ### Create fitness and individual
    if not hasattr(creator, "FitnessMin"):
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))

    if not hasattr(creator, "Individual"):
        creator.create("Individual", list, fitness=creator.FitnessMin)

    ### Set up the toolbox
    toolbox = base.Toolbox()
    toolbox.register("individual", initStrategyIndividual, creator.Individual)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)
    toolbox.register("evaluate", evaluateStrategy)
    toolbox.register("mate", crossoverStrategy)
    toolbox.register("mutate", mutateStrategy, indpb=0.15)
    toolbox.register("select", tools.selTournament, tournsize=2)

    population = toolbox.population(n=66)  ## Create the initial population

    ### Evaluate
    for individual in population:
        individual.fitness.values = toolbox.evaluate(individual)


    for generation in range(8):
        offspring = toolbox.select(population, len(population))
        offspring = list(map(toolbox.clone, offspring))

        for i in range(0, len(offspring) - 1, 2):
            if random.random() < CXPB:
                toolbox.mate(offspring[i], offspring[i + 1])

            if random.random() < MUTPB:
                toolbox.mutate(offspring[i])
                toolbox.mutate(offspring[i + 1])

        for individual in offspring:
            individual.fitness.values = toolbox.evaluate(individual)

        population = offspring

    best = tools.selBest(population, 1)[0]  ## Get the best individual

    pitstop_tyres = []
    pitstop_laps = []

    for i in range(0, len(best), 2):
        pitstop_tyres.append(best[i])
        pitstop_laps.append(best[i + 1])

    ### Create the best car
    best_car = Car(
        car.lap_time_factor,
        car.grip_loss_factor,
        car.initial_tyre.compound,
        pitstop_tyres,
        pitstop_laps,
        car.laps
    )

    best_car.simulateRace()

    return best_car

# function that will run the genetic algorithms to try and find the best strategy for the provided scenarios
def geneticStrategies(cars):
    best_cars = []

    for i in range(len(cars)):
        best_car = geneticAlgorithmsStrategy(cars[i])
        best_cars.append(best_car)

    return best_cars

# function that will initialise a strategy for GA with the given start tyre
# will also randomly generate pitstop numbers
def initStrategyIndividual(ind_class):
    strategy = StrategyGA()
    individual = []

    for i in range(len(strategy.pitstop_tyres)):
        individual.append(strategy.pitstop_tyres[i])
        individual.append(strategy.pitstop_laps[i])

    return ind_class(individual)

# function that will mutate an individual
def mutateStrategy(individual, indpb):

    ### Certain genes within an individual are adjusted randomly to increase the diversity among different pit-stop strategies. These adjustments specifically concern tire types and the laps on which pit stops are made.
    for i in range(len(individual)):

        if random.random() < indpb:
            if i % 2 == 0:
                individual[i] = random.choice([
                    Compound.SOFT, Compound.MEDIUM, Compound.HARD
                ])
            else:
                individual[i] = individual[i] + random.choice([-1, 1])

    return individual,

# objective function for particle swarm optimisation
# NOTE: you will need to use the global keyword in your code here
def objectiveStrategy(particles):
    pass

# helper function that will print out a neat degradation chart for all three tyres
def printDegChart():
    soft_tyre = Tyre(Compound.SOFT)
    medium_tyre = Tyre(Compound.MEDIUM)
    hard_tyre = Tyre(Compound.HARD)

    soft_values = testTyreGripDegradation(soft_tyre, STARTING_FUEL, RACE_LAPS)
    medium_values = testTyreGripDegradation(medium_tyre, STARTING_FUEL, RACE_LAPS)
    hard_values = testTyreGripDegradation(hard_tyre, STARTING_FUEL, RACE_LAPS)

    laps = range(RACE_LAPS)

    plt.plot(laps, soft_values, label="Soft")
    plt.plot(laps, medium_values, label="Medium")
    plt.plot(laps, hard_values, label="Hard")

    plt.xlabel("Lap")
    plt.ylabel("Grip")
    plt.title("Tyre Grip Degradation")
    plt.legend()
    plt.show()

# function that will print out the information of all of our simulated runs
def printFinalStrategies(cars):
    # go through each car in turn
    print()
    for i in range(len(cars)):
        # print out the header and the race time for this strategy
        print('==== Strategy ', i, '====')
        print('Race time:', cars[i].total_race_time)

        # print out the initial starting tyre
        if cars[i].initial_tyre == Compound.SOFT:
            print('Initial Tyre: Soft')
        elif cars[i].initial_tyre == Compound.MEDIUM:
            print('Initial Tyre: Medium')
        elif cars[i].initial_tyre == Compound.HARD:
            print('Initial Tyre: Hard')

        # print out the pit stops and the tyres
        for j in range(len(cars[i].pitstop_laps)):
            print('Stop', j+1, 'Lap:', cars[i].pitstop_laps[j] + 1)
            if cars[i].pitstop_tyres[j] == Compound.SOFT:
                print('Change to Tyre: Soft')
            elif cars[i].pitstop_tyres[j] == Compound.MEDIUM:
                print('Change to Tyre: Medium')
            elif cars[i].pitstop_tyres[j] == Compound.HARD:
                print('Change to Tyre: Hard')

# helper function that will print out a neat lap chart for all three tyres
def printLapChart():
    soft_tyre = Tyre(Compound.SOFT)
    medium_tyre = Tyre(Compound.MEDIUM)
    hard_tyre = Tyre(Compound.HARD)

    soft_values = testTyreLapDegradation(soft_tyre, STARTING_FUEL, RACE_LAPS)
    medium_values = testTyreLapDegradation(medium_tyre, STARTING_FUEL, RACE_LAPS)
    hard_values = testTyreLapDegradation(hard_tyre, STARTING_FUEL, RACE_LAPS)

    laps = range(RACE_LAPS)

    plt.plot(laps, soft_values, label="Soft")
    plt.plot(laps, medium_values, label="Medium")
    plt.plot(laps, hard_values, label="Hard")

    plt.xlabel("Lap")
    plt.ylabel("Lap Time (seconds)")
    plt.title("Lap Time Progression")
    plt.legend()
    plt.show()


# Tyre Usage Distribution
def printTyrePieChart():
    tyres = ["Hard", "Soft"]
    laps = [33, 19]

    plt.figure()
    plt.pie(laps, labels=tyres, autopct="%1.1f%%", startangle=90)
    plt.title("Tyre Usage Distribution")
    plt.show()


# function that will run particle swarm optimisation in an attempt to find a solution
def PSOStrategies(cars):
    pass

# function that performs a roulette wheel randomisation on the two given values and returns the chosen on
def rouletteWheel(a, b):
    if random.random() < 0.5:  ## Specify that each of the two parameters has a 50% probability of being selected.
        return a
    else:
        return b

# sets up a simulated annealing run with a given initial Strategy
def simAnnealStrategy(cars):
    best_cars = []  ## Create a list of results

    ### Process the race cars one by one
    for i in range(len(cars)):
        car = cars[i]
        annealer = StrategyAnnealer(car)

        best_state, best_energy = annealer.anneal()  ## Run the algorithm and receive the results
        best_cars.append(best_state) ## save

    return best_cars

# simulates the grip loss of a tyre for the set number of laps, fuel load. will
# return a list of grip values for that tyre
def testTyreGripDegradation(tyre, starting_fuel, laps):
    # the list of grip values to return and the current fuel
    grip_values = []
    current_fuel = starting_fuel

    # simulate the grip loss for every lap of the tyre and add the grip to the
    # list of values
    for i in range(laps):
        tyre.addLap(current_fuel, 1.0);
        current_fuel -= FUEL_PER_LAP
        grip_values.append(tyre.grip)

    # return the list
    return grip_values

# simulates the lap time of a tyre for a set number of laps, and fuel load, will
# return a list of laptimes for the tyre
def testTyreLapDegradation(tyre, starting_fuel, laps):
    # the list of grip values to return and the current fuel
    time_values = []
    current_fuel = starting_fuel

    # simulate the grip loss for every lap of the tyre and add the grip to the
    # list of values
    for i in range(laps):
        tyre.addLap(current_fuel, 1.0);
        time_values.append(tyre.calculateLapTime(current_fuel, 1.0))
        current_fuel -= FUEL_PER_LAP

    # return the list
    return time_values




# Task6
def task6():

 ### Exhaustively search all possible single-pit-stop strategies to identify the one that results in the shortest total race time.
    best_time = 10000
    best_car = None

    tyres = [Compound.SOFT, Compound.MEDIUM, Compound.HARD]

    # Search all one-stop strategies
    for initial_tyre in tyres:
        for pit_tyre in tyres:
            for lap in range(1, 51):

                car = Car(
                    1.0, 1.0,
                    initial_tyre,
                    [pit_tyre],
                    [lap],
                    RACE_LAPS
                )

                car.simulateRace()

                if car.total_race_time < best_time:
                    best_time = car.total_race_time
                    best_car = car

    print("========== Task 6: One-Stop Strategy ==========")
    print("Best time:", best_time)
    print("Initial tyre:", best_car.initial_tyre.compound.name)
    print("Pit stop lap:", best_car.pitstop_laps[0] + 1)
    print("Change to tyre:", best_car.pitstop_tyres[0].compound.name)

    if best_time < 4604:
        print("Target achieved!")
    else:
        print("Target not achieved!")




# the below code should only run it this script has been called directly
if __name__ == '__main__':

    ### Run Task 1 unit tests
    print("========== Task 1 Tests ==========")
    test_result = unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromTestCase(UnitTests))

    if test_result.wasSuccessful():
        print("Task 1 tests passed!")

         ### Run Task 2 tests
        car = Car(1.0, 1.0, Compound.MEDIUM,[Compound.SOFT, Compound.HARD], [22, 44], RACE_LAPS)

        print("Before:")
        for i in range(len(car.pitstop_tyres)):
            print(car.pitstop_tyres[i].compound)

        car.changeCompound()

        print("After:")
        for i in range(len(car.pitstop_tyres)):
            print(car.pitstop_tyres[i].compound)

        print("Before:", car.pitstop_laps)
        car.changeLap()
        print("After:", car.pitstop_laps)

        result = car.energy()

        print("Energy:", result)

        print("Before:")
        print("Tyres:", [tyre.compound for tyre in car.pitstop_tyres])
        print("Laps:", car.pitstop_laps)

        car.move()

        print("After:")
        print("Tyres:", [tyre.compound for tyre in car.pitstop_tyres])
        print("Laps:", car.pitstop_laps)

        annealer = StrategyAnnealer(car)

        print("Initial energy:", annealer.energy())

        annealer.move()

        print("New energy:", annealer.energy())

        ### Run Task 2 tests
        print("========== Task 2 Function Tests ==========")
        print("Task 2 function tests completed!")
        ### Create six  cars
        car_1 = Car(1.0, 1.0, Compound.MEDIUM,[Compound.SOFT, Compound.HARD], [22, 44], RACE_LAPS)
        car_2 = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT], [20], RACE_LAPS)
        car_3 = Car(1.0, 1.0, Compound.HARD, [Compound.SOFT], [20], RACE_LAPS)
        car_4 = Car(1.0, 1.0, Compound.SOFT, [Compound.MEDIUM, Compound.SOFT], [20, 40], RACE_LAPS)
        car_5 = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT, Compound.SOFT], [20, 40], RACE_LAPS)
        car_6 = Car(1.0, 1.0, Compound.HARD, [Compound.SOFT, Compound.SOFT], [20, 40], RACE_LAPS)

        ### Run simulated annealing
        print("========== Task 2 Optimisation ==========")
        results = simAnnealStrategy([car_1, car_2, car_3, car_4, car_5, car_6])

        printFinalStrategies(results)  ## Print the results

        printDegChart()
        printLapChart()

        ### Run Task 3 tests (GA)
        print("========== Task 3 Genetic Algorithm ==========")

        ga_results = geneticStrategies([
            car_1, car_2, car_3, car_4, car_5, car_6
        ])

        print("========== Genetic Algorithm Results ==========")
        printFinalStrategies(ga_results)

        # Task 5: Create six initial strategies

        task5_cars = [
            # One-stop strategies
            Car(1.0, 1.0, Compound.SOFT, [Compound.MEDIUM], [20], RACE_LAPS),
            Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT], [20], RACE_LAPS),
            Car(1.0, 1.0, Compound.HARD, [Compound.SOFT], [20], RACE_LAPS),

            # Two-stop strategies
            Car(1.0, 1.0, Compound.SOFT, [Compound.MEDIUM, Compound.SOFT], [20, 40], RACE_LAPS),
            Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT, Compound.SOFT], [20, 40], RACE_LAPS),
            Car(1.0, 1.0, Compound.HARD, [Compound.SOFT, Compound.SOFT], [20, 40], RACE_LAPS)
        ]

        # Task 5: Run Simulated Annealing
        print("========== Task 5 Simulated Annealing ==========")
        task5_sa_results = simAnnealStrategy(task5_cars)
        printFinalStrategies(task5_sa_results)

        # Task 5: Run Genetic Algorithm
        print("========== Task 5 Genetic Algorithm ==========")
        task5_ga_results = geneticStrategies(task5_cars)
        printFinalStrategies(task5_ga_results)

        ### Run Task 6
        task6()
        printTyrePieChart()


    else:
        print("Task 1 tests failed. Please check the code.")









    # define three cars that will do a one stop starting with each compound
    #test_car_1 = Car(1.0, 1.0, Compound.SOFT, [Compound.MEDIUM], [20], RACE_LAPS)
    #test_car_2 = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT], [20], RACE_LAPS)
    #test_car_3 = Car(1.0, 1.0, Compound.HARD, [Compound.SOFT], [20], RACE_LAPS)

    # define two  cars that will do a two stop strategy
    #test_car_4 = Car(1.0, 1.0, Compound.SOFT, [Compound.MEDIUM, Compound.SOFT], [20, 40], RACE_LAPS)
    #test_car_5 = Car(1.0, 1.0, Compound.MEDIUM, [Compound.SOFT, Compound.SOFT], [20, 40], RACE_LAPS)
    #test_car_6 = Car(1.0, 1.0, Compound.HARD, [Compound.SOFT, Compound.SOFT], [20, 40], RACE_LAPS)

    # run all three optimisation methods on all six cars
    #simanneal_results = simAnnealStrategy([test_car_1, test_car_2, test_car_3, test_car_4, test_car_5, test_car_6])
    #genetic_results = geneticStrategies([test_car_1, test_car_2, test_car_3, test_car_4, test_car_5, test_car_6])
    #pso_results = PSOStrategies([test_car_1, test_car_2, test_car_3, test_car_4, test_car_5, test_car_6])

    # print out the strategies
    #print('======== Annealed Strategies ========')
    #printFinalStrategies(simanneal_results)
    #print('======== Evolved Strategies ========')
    #printFinalStrategies(genetic_results)
    #print('======== Swarm Strategies ========')
    #printFinalStrategies(pso_results)
